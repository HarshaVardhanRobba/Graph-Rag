"""Parse one chunk of text into a validated, cleaned ChunkExtraction.

This is the only place in ingestion that spends LLM money, so every call goes
through the Postgres cache first.
"""

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI
from pydantic import ValidationError
from sqlalchemy import Engine, text

from backend.app.ontology import (
    ENTITY_RELS,
    EXTRACTION_SCHEMA,
    EXTRACTION_TOOL,
    EXTRACTION_TOOL_NAME,
    LLM_NODE_TYPES,
    ONTOLOGY_VERSION,
    PAPER_LINKS,
    REL_TYPES,
    ChunkExtraction,
    clean_extraction,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 2  # 1C.5.3: 3 attempts per chunk in total
ERROR_HINT_CHARS = 300  # 1C.5.2: how much of the error to show the model


class ExtractionError(Exception):
    """Raised when a chunk still fails after every attempt (1C.8.1)."""


# ---------------------------------------------------------------------------
# 1C.3 Prompt
# ---------------------------------------------------------------------------
def _build_system_prompt() -> str:
    relations = "\n".join(
        f"- {rel}: {REL_TYPES[rel][0]} -> {REL_TYPES[rel][1]}" for rel in ENTITY_RELS
    )
    links = "\n".join(f"- {link}: this paper -> Method" for link in PAPER_LINKS)
    return f"""You extract a knowledge graph from one chunk of a research paper abstract.

Entity types: {", ".join(LLM_NODE_TYPES)}.
- Method: a model, algorithm, architecture or technique (e.g. "BERT", "Self-RAG", "BM25").
- Dataset: a named dataset or benchmark (e.g. "Natural Questions", "PopQA").
- Task: a problem being solved (e.g. "open-domain question answering").
- Metric: an evaluation measure (e.g. "exact match", "F1", "faithfulness").

Relations between entities (direction is fixed, source -> target):
{relations}

Paper links (from the paper this chunk belongs to):
{links}
PROPOSES means this paper introduces the method. USES means it uses a method it did not introduce.

Rules:
1. Extract only what the text states. Do not use outside knowledge or guess.
2. Use the shortest common name for each entity ("RAG", not "the RAG framework").
3. Never use pronouns or phrases like "our method", "the proposed approach" or "this model".
   If the paper's own method has no name, do not create an entity for it.
4. Every relation source/target and paper-link method must exactly match an entity name you
   listed.
5. confidence (0-1) says how explicitly the text states the item: 0.9+ stated directly,
   0.6-0.8 clearly implied, below 0.5 a guess.
6. If the chunk contains nothing relevant, return empty lists."""


SYSTEM_PROMPT = _build_system_prompt()

# Rough fixed input per call: system prompt + tool schema (1C.1.3 assumes ~700).
PROMPT_OVERHEAD_TOKENS = (len(SYSTEM_PROMPT) + len(json.dumps(EXTRACTION_SCHEMA))) // 4 + 50


def build_user_message(chunk_text: str, error_hint: str | None = None) -> str:
    message = f"Chunk text:\n\n{chunk_text}"
    if error_hint:
        message += (
            "\n\nYour previous answer was rejected with this error:\n"
            f"{error_hint}\n"
            "Fix the problem and call the tool again."
        )
    return message


# ---------------------------------------------------------------------------
# 1C.2 Cache
# ---------------------------------------------------------------------------
def cache_key(chunk_text: str, model: str) -> str:
    """SHA-256 of ontology version | model | chunk text (1C.2.1)."""
    raw = f"{ONTOLOGY_VERSION}|{model}|{chunk_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ExtractionCache(Protocol):
    def get(self, key: str) -> ChunkExtraction | None: ...
    def put(self, key: str, model: str, extraction: ChunkExtraction) -> None: ...
    def existing_keys(self, keys: list[str]) -> set[str]: ...


class PostgresExtractionCache:
    """extraction_cache table from backend/app/database/schema.py."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get(self, key: str) -> ChunkExtraction | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                text("SELECT result FROM extraction_cache WHERE cache_key = :key"),
                {"key": key},
            ).first()
        return None if row is None else ChunkExtraction.model_validate(row.result)

    def put(self, key: str, model: str, extraction: ChunkExtraction) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO extraction_cache (cache_key, ontology_version, model, result)
                    VALUES (:key, :version, :model, CAST(:result AS jsonb))
                    ON CONFLICT (cache_key) DO NOTHING
                    """
                ),
                {
                    "key": key,
                    "version": ONTOLOGY_VERSION,
                    "model": model,
                    "result": extraction.model_dump_json(),
                },
            )

    def existing_keys(self, keys: list[str]) -> set[str]:
        if not keys:
            return set()
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("SELECT cache_key FROM extraction_cache WHERE cache_key = ANY(:keys)"),
                {"keys": keys},
            )
            return {row.cache_key for row in rows}


# ---------------------------------------------------------------------------
# 1C.4 Forced tool call
# ---------------------------------------------------------------------------
class MissingToolCallError(Exception):
    pass


@dataclass(frozen=True)
class ModelConfig:
    """One model's call settings. Newer reasoning models may reject `temperature`,
    and spend part of max_tokens on hidden reasoning, so both are per model."""

    name: str
    max_tokens: int = 1500
    temperature: float | None = 0.0


def call_model(client: OpenAI, model: ModelConfig, user_message: str) -> str:
    """Return the JSON arguments of the forced tool call."""
    optional = {} if model.temperature is None else {"temperature": model.temperature}
    response = client.chat.completions.create(
        model=model.name,
        max_completion_tokens=model.max_tokens,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        tools=[EXTRACTION_TOOL],
        tool_choice={"type": "function", "function": {"name": EXTRACTION_TOOL_NAME}},
        **optional,
    )
    if response.usage:
        logger.debug(
            "%s tokens in=%s out=%s",
            model.name,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )
    tool_calls = response.choices[0].message.tool_calls
    if not tool_calls:
        raise MissingToolCallError("The model did not call the extraction tool.")
    return tool_calls[0].function.arguments


# ---------------------------------------------------------------------------
# 1C.5 - 1C.6 Attempts with one model: call, validate, retry, clean
# ---------------------------------------------------------------------------
def _item_count(extraction: ChunkExtraction) -> int:
    return len(extraction.entities) + len(extraction.relations) + len(extraction.paper_links)


def _extract_with(
    chunk_text: str, client: OpenAI, model: ModelConfig, min_conf: float
) -> tuple[ChunkExtraction, Counter[str], int]:
    """Up to 1 + MAX_RETRIES attempts. Returns (cleaned, drop reasons, raw item count)."""
    error_hint: str | None = None
    last_error: Exception | None = None
    for attempt in range(1 + MAX_RETRIES):
        try:
            arguments = call_model(client, model, build_user_message(chunk_text, error_hint))
            raw = ChunkExtraction.model_validate_json(arguments)  # 1C.5.1
        except (ValidationError, MissingToolCallError) as exc:  # 1C.5.2
            last_error = exc
            error_hint = str(exc)[:ERROR_HINT_CHARS]
            logger.warning("%s attempt %d failed: %s", model.name, attempt + 1, error_hint)
            continue

        cleaned, dropped = clean_extraction(raw, min_conf=min_conf)  # 1C.6
        if dropped:
            logger.info("%s dropped %s", model.name, dict(dropped))
        return cleaned, dropped, _item_count(raw)

    raise ExtractionError(f"{model.name} failed after {1 + MAX_RETRIES} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Escalation: when is a chunk "difficult"?
# ---------------------------------------------------------------------------
MIN_ITEMS_TO_JUDGE = 4  # don't judge a 2-item answer by its drop ratio


def is_difficult(dropped: Counter[str], raw_count: int, drop_ratio: float) -> bool:
    """Cleaning threw away more than `drop_ratio` of the answer: the model was confused.
    Duplicates are harmless, so they don't count as bad items."""
    if raw_count < MIN_ITEMS_TO_JUDGE:
        return False
    bad = sum(n for reason, n in dropped.items() if reason != "duplicate")
    return bad / raw_count > drop_ratio


@dataclass
class ExtractionResult:
    extraction: ChunkExtraction
    from_cache: bool = False
    escalated: bool = False


# ---------------------------------------------------------------------------
# 1C.2 - 1C.8 The whole flow for one chunk
# ---------------------------------------------------------------------------
def extract_chunk(
    chunk_text: str,
    *,
    client: OpenAI,
    cache: ExtractionCache,
    model: ModelConfig,
    min_conf: float,
    fallback: ModelConfig | None = None,
    drop_ratio: float = 0.5,
) -> ExtractionResult:
    # The key uses the primary model: it means "this chunk under this extraction setup".
    # The cache row's `model` column records which model actually produced the result.
    key = cache_key(chunk_text, model.name)

    cached = cache.get(key)  # 1C.2.2
    if cached is not None:
        return ExtractionResult(cached, from_cache=True)

    primary: ChunkExtraction | None = None
    try:
        primary, dropped, raw_count = _extract_with(chunk_text, client, model, min_conf)
        if fallback is None or not is_difficult(dropped, raw_count, drop_ratio):
            cache.put(key, model.name, primary)  # 1C.7.1: only after validation + cleaning
            return ExtractionResult(primary)
        logger.info("escalating to %s: cleaning dropped %s", fallback.name, dict(dropped))
    except ExtractionError:
        if fallback is None:
            raise  # 1C.8.1
        logger.info("escalating to %s: %s failed every attempt", fallback.name, model.name)

    try:
        strong, _, _ = _extract_with(chunk_text, client, fallback, min_conf)
    except ExtractionError:
        if primary is None:
            raise  # both models failed
        cache.put(key, model.name, primary)  # strong model failed: keep the cheap answer
        return ExtractionResult(primary)

    cache.put(key, fallback.name, strong)
    return ExtractionResult(strong, escalated=True)


# ---------------------------------------------------------------------------
# 1C.1 Cost estimate
# ---------------------------------------------------------------------------
OUTPUT_TOKENS_PER_CHUNK = 350


def estimate_cost(
    chunks: list[dict],
    *,
    cache: ExtractionCache,
    model: str,
    price_in_per_mtok: float | None,
    price_out_per_mtok: float | None,
) -> dict:
    keys = {cache_key(chunk["text"], model): chunk for chunk in chunks}
    cached = cache.existing_keys(list(keys))
    todo = [chunk for key, chunk in keys.items() if key not in cached]  # 1C.1.2

    input_tokens = sum(len(c["text"]) // 4 + PROMPT_OVERHEAD_TOKENS for c in todo)
    output_tokens = OUTPUT_TOKENS_PER_CHUNK * len(todo)

    estimate = {
        "model": model,
        "chunks_total": len(chunks),
        "chunks_cached": len(chunks) - len(todo),
        "chunks_to_extract": len(todo),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usd": None,
    }
    if price_in_per_mtok is not None and price_out_per_mtok is not None:  # 1C.1.4
        estimate["usd"] = round(
            input_tokens / 1e6 * price_in_per_mtok + output_tokens / 1e6 * price_out_per_mtok, 4
        )
    return estimate
