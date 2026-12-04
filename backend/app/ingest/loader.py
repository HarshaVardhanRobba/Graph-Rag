"""Ingestion loader.

Steps, in the order a full ingestion runs them (from the project root, Docker running):
    uv run python -m backend.app.ingest.loader --dry-run      # 1C.1 cost estimate
    uv run python -m backend.app.ingest.loader                # 1C extraction (cached)
    uv run python -m backend.app.ingest.loader --resolve      # 1D entity resolution only
    uv run python -m backend.app.ingest.loader --load         # 1D + 1E: write both stores
    uv run python -m backend.app.ingest.loader --verify       # 1E.5 cross-store checks
    uv run python -m backend.app.ingest.loader --load --reset # clean rebuild (1E.6.3)
"""

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from neo4j import Driver, GraphDatabase
from openai import OpenAI
from sqlalchemy import Engine, create_engine

from backend.app.database.schema import ensure_schema_sync
from backend.app.embeddings import embed_texts
from backend.app.gateway_client import GatewayClient
from backend.app.ingest.chunking import chunk_paper, load_chunks, save_chunks
from backend.app.ingest.extractor import (
    EXTRACT_REQUEST_CLASS,
    ExtractionError,
    ModelConfig,
    PostgresExtractionCache,
    cache_key,
    estimate_cost,
    legacy_extract_model,
    migrate_legacy_keys,
    extract_chunks,
)
from backend.app.ingest.fetch_arxiv import PAPERS_PATH, load_papers, save_papers
from backend.app.ingest.graph_rows import build_graph_rows
from backend.app.ingest.graph_writer import (
    load_papers_and_authors,
    reset_graph,
    setup_constraints,
    write_graph_rows,
)
from backend.app.ingest.resolve import (
    MERGES_PATH,
    LLMJudge,
    Resolution,
    aliases_for,
    collect_mentions,
    resolve_mentions,
    write_merges,
)
from backend.app.ingest.vector_writer import (
    chunk_records,
    entity_records,
    reset_vectors,
    store_chunks,
    store_entities,
)
from backend.app.ingest.verify import verify_load
from backend.app.ontology import ChunkExtraction
from backend.app.settings import get_settings

EXTRACTIONS_PATH = Path("data/extractions.jsonl")
Log = Callable[[str], None]  # where progress lines go: print, or an ingest job's log

logger = logging.getLogger("loader")


def run_extraction(
    chunks: list[dict],
    cache: PostgresExtractionCache,
    log: Log = print,
    gateway: GatewayClient | None = None,
) -> None:
    settings = get_settings()
    # Deferrable gateway jobs: the gateway retries, fails over and rate-limits (1C.8.3).
    gateway = gateway or GatewayClient.from_settings(settings)

    primary = ModelConfig(EXTRACT_REQUEST_CLASS, settings.extract_max_tokens, temperature=0.0)
    fallback = (
        # temperature=None: the stronger models may reject the parameter.
        ModelConfig(settings.extract_fallback_class, settings.extract_fallback_max_tokens, None)
        if settings.extract_fallback_class
        else None
    )
    strong = fallback.request_class if fallback else "none"
    log(f"primary={primary.request_class} fallback={strong}")

    results = extract_chunks(
        chunks,
        runner=gateway,
        cache=cache,
        model=primary,
        min_conf=settings.min_extract_conf,
        fallback=fallback,
        drop_ratio=settings.escalate_drop_ratio,
        max_in_flight=settings.gateway_max_in_flight,
    )

    ok, cached, escalated, failed = 0, 0, 0, []
    EXTRACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXTRACTIONS_PATH.open("w", encoding="utf-8") as out:
        for i, (chunk, result) in enumerate(zip(chunks, results, strict=True), start=1):
            if isinstance(result, ExtractionError):  # 1C.8.2: one bad chunk never stops the run
                logger.error("%s: %s", chunk["chunk_id"], result)
                failed.append(chunk["chunk_id"])
                continue

            ok += 1
            cached += result.from_cache
            escalated += result.escalated
            extraction = result.extraction
            record = {
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "escalated": result.escalated,
                "extraction": extraction.model_dump(),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            source = "cache" if result.from_cache else ("fallback" if result.escalated else "api")
            log(
                f"[{i}/{len(chunks)}] {chunk['chunk_id']} ({source}): "
                f"{len(extraction.entities)} entities, {len(extraction.relations)} relations, "
                f"{len(extraction.paper_links)} paper links"
            )

    log(
        f"done: {ok} extracted ({cached} from cache, {escalated} escalated), "
        f"{len(failed)} failed -> {EXTRACTIONS_PATH}"
    )
    if failed:
        log("failed chunks: " + ", ".join(failed))


def load_cached_extractions(
    chunks: list[dict], cache: PostgresExtractionCache, model: str
) -> dict[str, ChunkExtraction]:
    """chunk_id -> extraction, read from the cache only (no API calls). Chunks that failed
    or were never extracted are simply missing, so they add no mentions (1D.1.3)."""
    found: dict[str, ChunkExtraction] = {}
    for chunk in chunks:
        extraction = cache.get(cache_key(chunk["text"], model, chunk.get("title", "")))
        if extraction is not None:
            found[chunk["chunk_id"]] = extraction
    return found


def run_resolution(
    chunks: list[dict],
    cache: PostgresExtractionCache,
    client: OpenAI,
    log: Log = print,
    gateway: GatewayClient | None = None,
) -> tuple[dict[str, ChunkExtraction], Resolution]:
    """`client` is OpenAI for embeddings only; the grey-zone judge goes through the gateway."""
    settings = get_settings()
    extractions = load_cached_extractions(chunks, cache, EXTRACT_REQUEST_CLASS)
    log(f"extractions: {len(extractions)}/{len(chunks)} chunks found in cache")
    mentions = collect_mentions(extractions.values())

    judge = (
        LLMJudge(
            gateway or GatewayClient.from_settings(settings),
            settings.resolve_judge_class,
            settings.resolve_max_tokens,
        )
        if settings.resolve_judge_class
        else None
    )
    resolution = resolve_mentions(
        mentions,
        embed=lambda texts: embed_texts(
            client, texts, settings.openai_embedding_model, settings.embedding_dim
        ),
        threshold=settings.resolve_threshold,
        grey_low=settings.resolve_grey_low,
        judge=judge,
    )
    write_merges(resolution.merges)

    reasons = Counter(merge.reason for merge in resolution.merges)
    log(
        f"resolved {len(mentions)} raw names -> {resolution.entity_count} entities, "
        f"{len(resolution.merges)} merges {dict(reasons)} -> {MERGES_PATH}"
    )
    log(
        f"judge ({settings.resolve_judge_class or 'off'}): "
        f"{resolution.judge_calls} grey-zone pairs, "
        f"{resolution.judge_errors} errors"
    )
    if resolution.judge_errors:
        log("warning: failed judgements count as 'different'; check the log with -v")
    for (node_type, canonical), names in sorted(aliases_for(resolution).items()):
        log(f"  {node_type}: {canonical}  <=  {', '.join(names)}")
    return extractions, resolution


def open_neo4j() -> Driver:
    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
        connection_timeout=10,
    )
    driver.verify_connectivity()
    return driver


def run_load(
    chunks: list[dict],
    cache: PostgresExtractionCache,
    engine: Engine,
    client: OpenAI,
    reset: bool,
    papers: list[dict] | None = None,
    log: Log = print,
) -> None:
    """1E.0 order: constraints, resolution over cached extractions, papers and authors,
    entities/edges/chunks/mentions, then vectors, then the cross-store check."""
    settings = get_settings()
    database = settings.neo4j_database

    def embed(texts: list[str]) -> list[list[float]]:
        return embed_texts(client, texts, settings.openai_embedding_model, settings.embedding_dim)

    driver = open_neo4j()
    try:
        if reset:
            reset_graph(driver, database)
            reset_vectors(engine)
            log("reset: deleted all Neo4j nodes and Postgres chunks/entity_vectors")
        setup_constraints(driver, database)

        extractions, resolution = run_resolution(chunks, cache, client, log)
        if len(extractions) < len(chunks):
            log(
                f"warning: {len(chunks) - len(extractions)} chunks have no cached extraction; "
                "run the extraction step first. They are loaded without mentions."
            )

        papers = papers if papers is not None else load_papers()
        rows = build_graph_rows(papers, chunks, extractions, resolution)  # 1E.2
        load_papers_and_authors(driver, database, rows)  # 1E.1
        counts = write_graph_rows(driver, database, rows, chunks)  # 1E.3
        log(
            f"neo4j: {len(rows.papers)} papers, {len(rows.authors)} authors, "
            + ", ".join(f"{name} {n}" for name, n in sorted(counts.items()))
        )

        stored_chunks = store_chunks(engine, embed, chunk_records(chunks, rows))  # 1E.4.2
        stored_entities = store_entities(engine, embed, entity_records(rows))  # 1E.4.3
        log(f"postgres: {stored_chunks} chunks, {stored_entities} entity vectors")

        run_verify(driver, engine, log)
    finally:
        driver.close()


def run_verify(driver: Driver, engine: Engine, log: Log = print) -> bool:
    checks, counts = verify_load(driver, get_settings().neo4j_database, engine)
    log(f"nodes: {dict(sorted(counts['nodes'].items()))}")
    log(f"relationships: {dict(sorted(counts['relationships'].items()))}")
    for check in checks:
        log(f"  {'PASS' if check.ok else 'FAIL'}  {check.name}: {check.detail}")
    return all(check.ok for check in checks)


def ingest_papers(
    new_papers: list[dict], *, max_chunks: int | None = None, log: Log = print
) -> dict:
    """3A.5: add papers to the corpus, then extract the new chunks and rebuild both stores.

    New papers are merged into data/papers.jsonl, so resolution (1D) runs over the whole
    corpus, not just the new papers; otherwise the same entity could become two nodes.
    Every chunk without a cached extraction is extracted, not only the new papers' chunks,
    so an interrupted ingest resumes where it stopped. Already-cached chunks cost nothing.
    max_chunks caps how many chunks are extracted (spend control); any beyond it are loaded
    without mentions and picked up by the next ingest.
    """
    settings = get_settings()
    existing = load_papers() if PAPERS_PATH.exists() else []
    known = {paper["id"] for paper in existing}
    added = [paper for paper in new_papers if paper["id"] not in known]
    papers = existing + added
    save_papers(papers)
    all_chunks = [chunk for paper in papers for chunk in chunk_paper(paper)]
    save_chunks(all_chunks)
    log(f"corpus: {len(added)} new papers, {len(papers)} total, {len(all_chunks)} chunks")

    titles = {paper["id"]: paper["title"] for paper in papers}
    chunks = [{**chunk, "title": titles.get(chunk["doc_id"], "")} for chunk in all_chunks]

    engine = create_engine(
        settings.postgres_url, pool_pre_ping=True, connect_args={"connect_timeout": 10}
    )
    try:
        ensure_schema_sync(engine, settings.embedding_dim)
        cache = PostgresExtractionCache(engine)
        # Extractions cached before the gateway switch are keyed by model name: reuse them.
        migrated = migrate_legacy_keys(chunks, cache, legacy_extract_model(), EXTRACT_REQUEST_CLASS)
        if migrated:
            log(f"cache: {migrated} extractions moved from pre-gateway keys (not re-extracted)")
        keys = {
            chunk["chunk_id"]: cache_key(chunk["text"], EXTRACT_REQUEST_CLASS, chunk["title"])
            for chunk in chunks
        }
        cached = cache.existing_keys(list(keys.values()))
        to_extract = [chunk for chunk in chunks if keys[chunk["chunk_id"]] not in cached]
        if max_chunks is not None:
            to_extract = to_extract[:max_chunks]
        log(f"extraction: {len(to_extract)} chunks to extract, {len(cached)} already cached")
        # OpenAI: embeddings only. Chat (extraction, judge) goes through the gateway.
        client = OpenAI(api_key=settings.openai_api_key, max_retries=5, timeout=60.0)
        if to_extract:
            run_extraction(to_extract, cache, log)
        run_load(chunks, cache, engine, client, reset=False, papers=papers, log=log)
    finally:
        engine.dispose()
    return {
        "papers_added": len(added),
        "papers_total": len(papers),
        "chunks_total": len(chunks),
        "chunks_extracted": len(to_extract),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion loader.")
    parser.add_argument("--dry-run", action="store_true", help="print the cost estimate only")
    parser.add_argument("--max-chunks", type=int, default=None, help="only the first N chunks")
    parser.add_argument("--resolve", action="store_true", help="run entity resolution (1D)")
    parser.add_argument("--load", action="store_true", help="resolve and load both stores (1E)")
    parser.add_argument("--verify", action="store_true", help="cross-store checks only (1E.5)")
    parser.add_argument(
        "--reset", action="store_true", help="with --load: empty both stores first (1E.6.3)"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.reset and not args.load:
        parser.error("--reset only works together with --load")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = get_settings()
    # Every chunk gets its paper's title: it is sent with the chunk and is part of the
    # cache key (see extractor.cache_key).
    titles = {paper["id"]: paper["title"] for paper in load_papers()}
    chunks = [{**chunk, "title": titles.get(chunk["doc_id"], "")} for chunk in load_chunks()]
    if args.max_chunks is not None:
        chunks = chunks[: args.max_chunks]

    engine = create_engine(
        settings.postgres_url, pool_pre_ping=True, connect_args={"connect_timeout": 10}
    )
    cache = PostgresExtractionCache(engine)

    try:
        ensure_schema_sync(engine, settings.embedding_dim)  # 1E.0 step 1: safe every run
        migrated = migrate_legacy_keys(chunks, cache, legacy_extract_model(), EXTRACT_REQUEST_CLASS)
        if migrated:
            print(f"cache: {migrated} extractions moved from pre-gateway keys (not re-extracted)")

        if args.verify:
            driver = open_neo4j()
            try:
                ok = run_verify(driver, engine)
            finally:
                driver.close()
            raise SystemExit(0 if ok else 1)

        if args.dry_run:
            estimate = estimate_cost(
                chunks,
                cache=cache,
                model=EXTRACT_REQUEST_CLASS,
                price_in_per_mtok=settings.extract_price_in_per_mtok,
                price_out_per_mtok=settings.extract_price_out_per_mtok,
            )
            for name, value in estimate.items():
                print(f"{name:>18}: {value}")
            if estimate["usd"] is None:
                print("set EXTRACT_PRICE_IN_PER_MTOK and EXTRACT_PRICE_OUT_PER_MTOK for dollars")
            if settings.extract_fallback_class:
                print(
                    f"note: estimate covers class {EXTRACT_REQUEST_CLASS} only; chunks escalated "
                    f"to class {settings.extract_fallback_class} cost extra"
                )
            return

        if not settings.openai_api_key:  # embeddings (resolution, load)
            raise SystemExit("OPENAI_API_KEY is empty in .env")
        if not settings.gateway_key and not (args.load or args.resolve):
            raise SystemExit("GATEWAY_KEY is empty in .env")
        # OpenAI: embeddings only. Chat (extraction, judge) goes through the gateway.
        client = OpenAI(api_key=settings.openai_api_key, max_retries=5, timeout=60.0)
        if args.load:
            run_load(chunks, cache, engine, client, reset=args.reset)
            return
        if args.resolve:
            run_resolution(chunks, cache, client)
            return
        run_extraction(chunks, cache)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
