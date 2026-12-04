"""Parse one chunk of text into a validated, cleaned ChunkExtraction.

This is the only place in ingestion that spends LLM money, so every call goes
through the Postgres cache first. Calls are deferrable gateway jobs (class "bulk").
"""

import hashlib
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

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

    `model` is the gateway request class ("bulk"): the gateway picks the real model.

    The title is part of the model's input, so it is part of the key: the same text under
    a different paper can produce a different extraction.
    """
    raw = f"{ONTOLOGY_VERSION}|{model}|{paper_title}|{chunk_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def legacy_extract_model() -> str:
    """The model name cache keys used before extraction moved to the LLM gateway.

    Until then `model` in cache_key was the real model (EXTRACT_MODEL, e.g. "gpt-4o-mini");
    now it is the gateway request class ("bulk"). Empty when EXTRACT_MODEL is unset.
    """
    return os.getenv("EXTRACT_MODEL", "").strip()


def migrate_legacy_keys(
    chunks: list[dict],
    cache: "ExtractionCache",
    legacy_model: str,
    request_class: str = "bulk",
) -> int:
    """Copy extractions cached under the pre-gateway key to the request-class key.

    Without this, every chunk extracted before the switch looks uncached: it gets
    extracted again (paid for twice) and can produce different entities, so the graph
    changes on a re-run. Idempotent: chunks that already have a request-class key, or
    no legacy entry, are skipped. Returns how many extractions were copied.
    """
    if not legacy_model or legacy_model == request_class:
        return 0
    pairs = {
        cache_key(c["text"], request_class, c.get("title", "")): cache_key(
            c["text"], legacy_model, c.get("title", "")
        )
        for c in chunks
    }
    have_new = cache.existing_keys(list(pairs))
    todo = {new: old for new, old in pairs.items() if new not in have_new}
    if not todo:
        return 0
    have_old = cache.existing_keys(list(todo.values()))
    copied = 0
    for new, old in todo.items():
        if old in have_old:
            extraction = cache.get(old)
            if extraction is not None:
                cache.put(new, legacy_model, extraction)
                copied += 1
    return copied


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
# 1C.4 Forced tool call, sent to the gateway as a deferrable job
# ---------------------------------------------------------------------------
EXTRACT_FEATURE = "kg-extraction"
EXTRACT_REQUEST_CLASS = "bulk"  # the gateway picks the model; the cache key uses this

# OpenAI tool format, same JSON schema as the ontology defines.
GATEWAY_TOOL: dict = {
    "type": "function",
    "function": {
        "name": EXTRACTION_TOOL["function"]["name"],
        "description": EXTRACTION_TOOL["function"]["description"],
        "parameters": EXTRACTION_SCHEMA,
    },
}
GATEWAY_TOOL_CHOICE: dict = {"type": "function", "function": {"name": EXTRACTION_TOOL_NAME}}


class MissingToolCallError(Exception):
    pass


class JobRunner(Protocol):
    """GatewayClient.submit_and_wait_many: tests pass a fake with the same method."""

    def submit_and_wait_many(
        self, jobs: list[dict], max_in_flight: int = 20
    ) -> list[dict | Exception]: ...


@dataclass(frozen=True)
class ModelConfig:
    """One extraction setup: which gateway request class, and its token budget."""

    request_class: str = "bulk"
    max_tokens: int = 1500
    temperature: float | None = 0.0


def doc_hash(chunk_text: str, paper_title: str = "") -> str:
    """Hash of exactly what the model is sent (title + chunk): new content, new job key."""
    return hashlib.sha256(f"{paper_title}\n{chunk_text}".encode()).hexdigest()[:16]


def idempotency_key(chunk_text: str, chunk_id: str, paper_title: str = "") -> str:
    return f"{doc_hash(chunk_text, paper_title)}:{chunk_id}:{ONTOLOGY_VERSION}"


def build_job(model: ModelConfig, user_message: str, key: str) -> dict:
    optional = {} if model.temperature is None else {"temperature": model.temperature}
    return {
        "feature": EXTRACT_FEATURE,
        "request_class": model.request_class,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "idempotency_key": key,
        "max_tokens": model.max_tokens,
        "tools": [GATEWAY_TOOL],
        "tool_choice": GATEWAY_TOOL_CHOICE,
        **optional,
    }


def tool_call_arguments(job: dict) -> tuple[str, str]:
    """(JSON arguments of the forced tool call, model that answered) from a finished job."""
    completion = job["result"]
    tool_calls = completion["choices"][0]["message"].get("tool_calls") or []
    if not tool_calls:
        raise MissingToolCallError("The model did not call the extraction tool.")
    return tool_calls[0]["function"]["arguments"], completion.get("model") or ""


# ---------------------------------------------------------------------------
# 1C.5 - 1C.6 Attempts with one request class: submit, validate, retry, clean
# ---------------------------------------------------------------------------
def _item_count(extraction: ChunkExtraction) -> int:
    return len(extraction.entities) + len(extraction.relations) + len(extraction.paper_links)


@dataclass
class _Attempted:
    """One chunk's outcome from _extract_round: a cleaned answer, or the error."""

    cleaned: ChunkExtraction | None = None
    dropped: Counter[str] | None = None
    raw_count: int = 0
    model: str = ""
    error: ExtractionError | None = None


def _extract_round(
    chunks: list[dict],
    runner: JobRunner,
    model: ModelConfig,
    min_conf: float,
    key_suffix: str = "",
    max_in_flight: int = 20,
) -> list[_Attempted]:
    """Up to 1 + MAX_RETRIES attempts per chunk; each attempt sends all pending chunks as
    one batch of jobs. Each chunk is {"text", "chunk_id", "title"?}. Input order kept."""
    outcomes = [_Attempted() for _ in chunks]
    hints: list[str | None] = [None] * len(chunks)
    errors: list[Exception | None] = [None] * len(chunks)
    pending = list(range(len(chunks)))
    for attempt in range(1 + MAX_RETRIES):
        if not pending:
            break
        jobs = []
        for i in pending:
            chunk = chunks[i]
            title = chunk.get("title", "")
            # A retry carries the error hint, so it is a new request: it needs a new key.
            key = idempotency_key(chunk["text"], chunk["chunk_id"], title) + key_suffix
            if attempt:
                key += f":retry{attempt}"
            message = build_user_message(chunk["text"], hints[i], title)
            jobs.append(build_job(model, message, key))
        results = runner.submit_and_wait_many(jobs, max_in_flight=max_in_flight)

        retry = []
        for i, job in zip(pending, results, strict=True):
            chunk_id = chunks[i]["chunk_id"]
            if isinstance(job, Exception):  # failed, dead, 400: the gateway gave up on it
                errors[i] = job
                logger.warning("%s %s job failed: %s", chunk_id, model.request_class, job)
                continue
            try:
                arguments, used_model = tool_call_arguments(job)
                raw = ChunkExtraction.model_validate_json(arguments)  # 1C.5.1
            except (ValidationError, MissingToolCallError) as exc:  # 1C.5.2
                errors[i] = exc
                hints[i] = str(exc)[:ERROR_HINT_CHARS]
                logger.warning(
                    "%s %s attempt %d failed: %s",
                    chunk_id,
                    model.request_class,
                    attempt + 1,
                    hints[i],
                )
                retry.append(i)
                continue

            cleaned, dropped = clean_extraction(raw, min_conf=min_conf)  # 1C.6
            if dropped:
                logger.info("%s %s dropped %s", chunk_id, model.request_class, dict(dropped))
            outcomes[i] = _Attempted(cleaned, dropped, _item_count(raw), used_model)
        pending = retry

    for i, outcome in enumerate(outcomes):
        if outcome.cleaned is None:
            outcome.error = ExtractionError(
                f"{model.request_class} failed after {1 + MAX_RETRIES} attempts: {errors[i]}"
            )
    return outcomes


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
# 1C.2 - 1C.8 The whole flow, for a batch of chunks
# ---------------------------------------------------------------------------
def extract_chunks(
    chunks: list[dict],
    *,
    runner: JobRunner,
    cache: ExtractionCache,
    model: ModelConfig,
    min_conf: float,
    fallback: ModelConfig | None = None,
    drop_ratio: float = 0.5,
    max_in_flight: int = 20,
) -> list[ExtractionResult | ExtractionError]:
    """Each chunk is {"text", "chunk_id", "title"?}. Results in input order; a chunk that
    failed every attempt gets its ExtractionError instead (1C.8.2: it never stops the run).

    The cache is checked BEFORE anything is submitted and written only AFTER validation and
    cleaning. The key uses the request class, not a model: the gateway picks the model, and
    the cache row's `model` column records the one that actually answered, for auditing.
    """
    results: list[ExtractionResult | ExtractionError | None] = [None] * len(chunks)
    keys = [cache_key(c["text"], model.request_class, c.get("title", "")) for c in chunks]

    todo: list[int] = []
    for i, key in enumerate(keys):
        cached = cache.get(key)  # 1C.2.2
        if cached is not None:
            results[i] = ExtractionResult(cached, from_cache=True)
        else:
            todo.append(i)
    if not todo:
        return results  # type: ignore[return-value]

    primary = _extract_round(
        [chunks[i] for i in todo], runner, model, min_conf, max_in_flight=max_in_flight
    )
    escalate: list[int] = []  # positions in `todo`
    for n, (i, outcome) in enumerate(zip(todo, primary, strict=True)):
        if outcome.error is not None:
            if fallback is None:
                results[i] = outcome.error  # 1C.8.1
            else:
                logger.info("escalating %s: every attempt failed", chunks[i]["chunk_id"])
                escalate.append(n)
            continue
        assert outcome.cleaned is not None and outcome.dropped is not None
        if fallback is None or not is_difficult(outcome.dropped, outcome.raw_count, drop_ratio):
            cache.put(keys[i], outcome.model, outcome.cleaned)  # 1C.7.1
            results[i] = ExtractionResult(outcome.cleaned)
        else:
            logger.info("escalating %s: dropped %s", chunks[i]["chunk_id"], dict(outcome.dropped))
            escalate.append(n)

    if escalate and fallback is not None:
        strong = _extract_round(
            [chunks[todo[n]] for n in escalate],
            runner,
            fallback,
            min_conf,
            key_suffix=f":{fallback.request_class}",  # different request: different key
            max_in_flight=max_in_flight,
        )
        for n, outcome in zip(escalate, strong, strict=True):
            i, cheap = todo[n], primary[n]
            if outcome.cleaned is not None:
                cache.put(keys[i], outcome.model, outcome.cleaned)
                results[i] = ExtractionResult(outcome.cleaned, escalated=True)
            elif cheap.cleaned is not None:  # strong class failed: keep the cheap answer
                logger.warning("fallback failed for %s: %s", chunks[i]["chunk_id"], outcome.error)
                cache.put(keys[i], cheap.model, cheap.cleaned)
                results[i] = ExtractionResult(cheap.cleaned)
            else:  # both failed
                results[i] = outcome.error

    return results  # type: ignore[return-value]


def extract_chunk(
    chunk_text: str,
    *,
    runner: JobRunner,
    cache: ExtractionCache,
    model: ModelConfig,
    min_conf: float,
    fallback: ModelConfig | None = None,
    drop_ratio: float = 0.5,
    paper_title: str = "",
    chunk_id: str = "chunk",
) -> ExtractionResult:
    """One chunk through extract_chunks. Raises ExtractionError when every attempt failed."""
    [result] = extract_chunks(
        [{"text": chunk_text, "chunk_id": chunk_id, "title": paper_title}],
        runner=runner,
        cache=cache,
        model=model,
        min_conf=min_conf,
        fallback=fallback,
        drop_ratio=drop_ratio,
    )
    if isinstance(result, ExtractionError):
        raise result
    return result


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
