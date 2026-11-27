"""Ingestion loader.

For now it covers Part 1C: a cost estimate (--dry-run) and the extraction run.
Parts 1D (resolve) and 1E (load Neo4j + Postgres) will be added to this file.

Usage (from the project root, with Docker's postgres running):
    uv run python -m backend.app.ingest.loader --dry-run
    uv run python -m backend.app.ingest.loader --max-chunks 5
"""

import argparse
import json
import logging
from pathlib import Path

from openai import OpenAI
from sqlalchemy import create_engine

from backend.app.ingest.chunking import load_chunks
from backend.app.ingest.extractor import (
    ExtractionError,
    ModelConfig,
    PostgresExtractionCache,
    estimate_cost,
    extract_chunk,
)
from backend.app.ingest.fetch_arxiv import load_papers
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion loader.")
    parser.add_argument("--dry-run", action="store_true", help="print the cost estimate only")
    parser.add_argument("--max-chunks", type=int, default=None, help="only the first N chunks")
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
        run_extraction(chunks, cache)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
