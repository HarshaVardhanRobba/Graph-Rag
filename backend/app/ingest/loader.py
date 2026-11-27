"""Ingestion loader.

Covers Part 1C (cost estimate with --dry-run, then the extraction run) and Part 1D
(--resolve: entity resolution over every cached extraction). Part 1E (load Neo4j +
Postgres) will be added to this file.

Usage (from the project root, with Docker's postgres running):
    uv run python -m backend.app.ingest.loader --dry-run
    uv run python -m backend.app.ingest.loader --max-chunks 5
    uv run python -m backend.app.ingest.loader --resolve
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from openai import OpenAI
from sqlalchemy import create_engine

from backend.app.embeddings import embed_texts
from backend.app.ingest.chunking import load_chunks
from backend.app.ingest.extractor import (
    ExtractionError,
    ModelConfig,
    PostgresExtractionCache,
    cache_key,
    estimate_cost,
    extract_chunk,
)
from backend.app.ingest.fetch_arxiv import load_papers
from backend.app.ingest.resolve import (
    MERGES_PATH,
    LLMJudge,
    aliases_for,
    collect_mentions,
    resolve_mentions,
    write_merges,
)
from backend.app.ontology import ChunkExtraction
from backend.app.settings import get_settings

EXTRACTIONS_PATH = Path("data/extractions.jsonl")

logger = logging.getLogger("loader")


def run_extraction(chunks: list[dict], cache: PostgresExtractionCache) -> None:
    settings = get_settings()
    # max_retries: the SDK retries rate limits, timeouts and 5xx with backoff (1C.8.3).
    client = OpenAI(api_key=settings.openai_api_key, max_retries=5, timeout=60.0)

    primary = ModelConfig(settings.extract_model, settings.extract_max_tokens, temperature=0.0)
    fallback = (
        # temperature=None: newer reasoning models may reject the parameter.
        ModelConfig(settings.extract_fallback_model, settings.extract_fallback_max_tokens, None)
        if settings.extract_fallback_model
        else None
    )
    print(f"primary={primary.name} fallback={fallback.name if fallback else 'none'}")

    ok, cached, escalated, failed = 0, 0, 0, []
    EXTRACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXTRACTIONS_PATH.open("w", encoding="utf-8") as out:
        for i, chunk in enumerate(chunks, start=1):
            try:
                result = extract_chunk(
                    chunk["text"],
                    client=client,
                    cache=cache,
                    model=primary,
                    min_conf=settings.min_extract_conf,
                    fallback=fallback,
                    drop_ratio=settings.escalate_drop_ratio,
                    paper_title=chunk.get("title", ""),
                )
            except ExtractionError as exc:  # 1C.8.2: one bad chunk never stops the run
                logger.error("%s: %s", chunk["chunk_id"], exc)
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
            print(
                f"[{i}/{len(chunks)}] {chunk['chunk_id']} ({source}): "
                f"{len(extraction.entities)} entities, {len(extraction.relations)} relations, "
                f"{len(extraction.paper_links)} paper links"
            )

    print(
        f"done: {ok} extracted ({cached} from cache, {escalated} escalated), "
        f"{len(failed)} failed -> {EXTRACTIONS_PATH}"
    )
    if failed:
        print("failed chunks:", ", ".join(failed))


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


def run_resolution(chunks: list[dict], cache: PostgresExtractionCache) -> None:
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key, max_retries=5, timeout=60.0)

    extractions = load_cached_extractions(chunks, cache, settings.extract_model)
    print(f"extractions: {len(extractions)}/{len(chunks)} chunks found in cache")
    mentions = collect_mentions(extractions.values())

    judge = (
        LLMJudge(client, settings.resolve_model, settings.resolve_max_tokens)
        if settings.resolve_model
        else None
    )
    resolution = resolve_mentions(
        mentions,
        embed=lambda texts: embed_texts(client, texts, settings.openai_embedding_model),
        threshold=settings.resolve_threshold,
        grey_low=settings.resolve_grey_low,
        judge=judge,
    )
    write_merges(resolution.merges)

    reasons = Counter(merge.reason for merge in resolution.merges)
    print(
        f"resolved {len(mentions)} raw names -> {resolution.entity_count} entities, "
        f"{len(resolution.merges)} merges {dict(reasons)} -> {MERGES_PATH}"
    )
    print(
        f"judge ({settings.resolve_model or 'off'}): {resolution.judge_calls} grey-zone pairs, "
        f"{resolution.judge_errors} errors"
    )
    if resolution.judge_errors:
        print("warning: failed judgements count as 'different'; check the log with -v")
    for (node_type, canonical), names in sorted(aliases_for(resolution).items()):
        print(f"  {node_type}: {canonical}  <=  {', '.join(names)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion loader.")
    parser.add_argument("--dry-run", action="store_true", help="print the cost estimate only")
    parser.add_argument("--max-chunks", type=int, default=None, help="only the first N chunks")
    parser.add_argument("--resolve", action="store_true", help="run entity resolution (1D)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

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
        if args.dry_run:
            estimate = estimate_cost(
                chunks,
                cache=cache,
                model=settings.extract_model,
                price_in_per_mtok=settings.extract_price_in_per_mtok,
                price_out_per_mtok=settings.extract_price_out_per_mtok,
            )
            for name, value in estimate.items():
                print(f"{name:>18}: {value}")
            if estimate["usd"] is None:
                print("set EXTRACT_PRICE_IN_PER_MTOK and EXTRACT_PRICE_OUT_PER_MTOK for dollars")
            if settings.extract_fallback_model:
                print(
                    f"note: estimate covers {settings.extract_model} only; chunks escalated to "
                    f"{settings.extract_fallback_model} cost extra"
                )
            return

        if not settings.openai_api_key:
            raise SystemExit("OPENAI_API_KEY is empty in .env")
        if args.resolve:
            run_resolution(chunks, cache)
            return
        run_extraction(chunks, cache)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
