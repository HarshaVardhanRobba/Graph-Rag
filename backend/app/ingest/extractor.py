"""Parse one chunk of text into a validated, cleaned ChunkExtraction.

This is the only place in ingestion that spends LLM money, so every call goes
through the Postgres cache first.
"""

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Literal, Protocol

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
    links = "\n".join(f"- {link}: this paper -> {REL_TYPES[link][1]}" for link in PAPER_LINKS)
    return f"""You extract a knowledge graph from one chunk of a research paper abstract.
You are given the paper's title and one chunk of its abstract.

Entity types: {", ".join(LLM_NODE_TYPES)}.
- Method: a named model, algorithm, architecture or technique (e.g. "BERT", "Self-RAG", "BM25").
- Dataset: a named dataset or benchmark (e.g. "Natural Questions", "PopQA", "TACRED").
- Task: a specific problem being solved (e.g. "open-domain question answering",
  "relation extraction").
- Metric: a named evaluation measure (e.g. "exact match", "F1", "accuracy", "ROUGE-L").

Relations between entities (direction is fixed, source -> target):
{relations}

Paper links (from the paper this chunk belongs to):
{links}

Rules:
1. Extract only what the title and chunk state. Do not use outside knowledge or guess.
2. The paper's own new method is usually named in the title (e.g. "MMRAG-RFT"). When the
   chunk says "our method", "we propose", "the proposed framework" or similar, it means that
   method: use its name from the title. If neither the title nor the chunk names it, skip it.
3. PROPOSES is only for the paper's own new method, usually the one named in the title.
   Existing methods, baselines, and general approaches the paper studies, builds on or
   compares against are USES. Example: a paper that benchmarks RAG systems USES RAG; it does
   not propose it.
4. INTRODUCES is only for a dataset or benchmark the text says this paper creates
   ("we introduce / construct / release / establish X"). A dataset the paper only evaluates
   on is an EVALUATED_ON target, never INTRODUCES. Well-known benchmarks such as TACRED,
   WebQA or Natural Questions are never INTRODUCES unless the text says the paper built them.
5. IMPROVES_ON only when the text explicitly says one named method outperforms or improves on
   another named method. Direction: the better/newer method -> the baseline. Never use it
   for "builds on", "extends" or "uses".
6. A Metric must be a named measure. Never "performance", "results", "state-of-the-art",
   "improvement" or "effectiveness".
7. A Dataset must be a named dataset or benchmark, never a research field
   ("Natural Language Processing").
8. A Task must be a specific problem, never a whole field ("NLP", "machine learning") or a
   vague word ("evaluation", "generation").
9. Use the shortest common name for each entity ("RAG", not "the RAG framework"). When the
   text gives an abbreviation, use it: "Retrieval-Augmented Generation Benchmark (RGB)"
   becomes "RGB". Never use pronouns.
10. Every relation source/target and paper-link target must exactly match an entity name
    you listed.
11. confidence (0-1) says how explicitly the text states the item: 0.9+ stated directly,
    0.6-0.8 clearly implied, below 0.5 a guess.
12. If the chunk contains nothing relevant, return empty lists."""


SYSTEM_PROMPT = _build_system_prompt()

# Rough fixed input per call: system prompt + tool schema (1C.1.3 assumes ~700).
PROMPT_OVERHEAD_TOKENS = (len(SYSTEM_PROMPT) + len(json.dumps(EXTRACTION_SCHEMA))) // 4 + 50


def build_user_message(
    chunk_text: str, error_hint: str | None = None, paper_title: str = ""
) -> str:
    # The title gives every chunk (not only chunk 0) the paper's context, so "our method"
    # in chunk 1+ can be resolved to the method named in the title.
    message = f"Paper title: {paper_title}\n\n" if paper_title else ""
    message += f"Chunk text:\n\n{chunk_text}"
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
def cache_key(chunk_text: str, model: str, paper_title: str = "") -> str:
    """SHA-256 of ontology version | model | paper title | chunk text (1C.2.1).

    The title is part of the model's input, so it is part of the key: the same text under
    a different paper can produce a different extraction.
    """
    raw = f"{ONTOLOGY_VERSION}|{model}|{paper_title}|{chunk_text}"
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
    # "chat" = Chat Completions. "responses" = the Responses API, needed by reasoning models
    # such as gpt-6.2-sol, which reject forced function tools on Chat Completions.
    api: Literal["chat", "responses"] = "chat"
    reasoning_effort: str | None = None  # responses API only, e.g. "low"


def _call_responses_api(client: OpenAI, model: ModelConfig, user_message: str) -> str:
    function = EXTRACTION_TOOL["function"]
    tool = {
        "type": "function",
        "name": function["name"],
        "description": function["description"],
        "parameters": function["parameters"],
        "strict": True,
    }
    optional = {"reasoning": {"effort": model.reasoning_effort}} if model.reasoning_effort else {}
    response = client.responses.create(
        model=model.name,
        max_output_tokens=model.max_tokens,
        instructions=SYSTEM_PROMPT,
        input=user_message,
        tools=[tool],
        tool_choice={"type": "function", "name": EXTRACTION_TOOL_NAME},
        **optional,
    )
    calls = [item for item in response.output if item.type == "function_call"]
    if not calls:
        raise MissingToolCallError("The model did not call the extraction tool.")
    return calls[0].arguments


def call_model(client: OpenAI, model: ModelConfig, user_message: str) -> str:
    """Return the JSON arguments of the forced tool call."""
    if model.api == "responses":
        return _call_responses_api(client, model, user_message)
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
    chunk_text: str, client: OpenAI, model: ModelConfig, min_conf: float, paper_title: str = ""
) -> tuple[ChunkExtraction, Counter[str], int]:
    """Up to 1 + MAX_RETRIES attempts. Returns (cleaned, drop reasons, raw item count)."""
    error_hint: str | None = None
    last_error: Exception | None = None
    for attempt in range(1 + MAX_RETRIES):
        try:
            message = build_user_message(chunk_text, error_hint, paper_title)
            arguments = call_model(client, model, message)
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
    paper_title: str = "",
) -> ExtractionResult:
    # The key uses the primary model: it means "this chunk under this extraction setup".
    # The cache row's `model` column records which model actually produced the result.
    key = cache_key(chunk_text, model.name, paper_title)

    cached = cache.get(key)  # 1C.2.2
    if cached is not None:
        return ExtractionResult(cached, from_cache=True)

    primary: ChunkExtraction | None = None
    try:
        primary, dropped, raw_count = _extract_with(
            chunk_text, client, model, min_conf, paper_title
        )
        if fallback is None or not is_difficult(dropped, raw_count, drop_ratio):
            cache.put(key, model.name, primary)  # 1C.7.1: only after validation + cleaning
            return ExtractionResult(primary)
        logger.info("escalating to %s: cleaning dropped %s", fallback.name, dict(dropped))
    except ExtractionError:
        if fallback is None:
            raise  # 1C.8.1
        logger.info("escalating to %s: %s failed every attempt", fallback.name, model.name)

    try:
        strong, _, _ = _extract_with(chunk_text, client, fallback, min_conf, paper_title)
    except Exception as exc:  # any fallback failure (API error included) keeps the cheap answer
        logger.warning("fallback %s failed: %s", fallback.name, exc)
        if primary is None:
            if not isinstance(exc, ExtractionError):
                raise ExtractionError(f"fallback {fallback.name} failed: {exc}") from exc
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
    # Chunks may carry a "title" (the loader adds it): it is part of the key and the input.
    keys = {cache_key(c["text"], model, c.get("title", "")): c for c in chunks}
    cached = cache.existing_keys(list(keys))
    todo = [chunk for key, chunk in keys.items() if key not in cached]  # 1C.1.2

    input_tokens = sum(
        (len(c["text"]) + len(c.get("title", ""))) // 4 + PROMPT_OVERHEAD_TOKENS for c in todo
    )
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
