from collections import Counter

import pytest

from backend.app.gateway_client import GatewayJobFailed
from backend.app.ingest import extractor
from backend.app.ingest.extractor import (
    ExtractionError,
    ModelConfig,
    cache_key,
    estimate_cost,
    extract_chunk,
    is_difficult,
)
from backend.app.ontology import ONTOLOGY_VERSION, ChunkExtraction
from backend.tests.fakes import completion

VALID = {
    "entities": [
        {"type": "Method", "name": "Self-RAG", "confidence": 0.9},
        {"type": "Method", "name": "RAG", "confidence": 0.9},
        {"type": "Metric", "name": "accuracy", "confidence": 0.3},  # dropped by cleaning
    ],
    "relations": [
        {"type": "IMPROVES_ON", "source": "Self-RAG", "target": "RAG", "confidence": 0.9}
    ],
    "paper_links": [{"type": "PROPOSES", "target": "Self-RAG", "confidence": 0.95}],
}
INVALID = {"entities": [{"type": "Paper", "name": "x", "confidence": 0.9}]}  # Paper not allowed
# 6 items, 5 of them dropped by cleaning (unknown endpoints): a confused answer.
MESSY = {
    "entities": [{"type": "Method", "name": "A", "confidence": 0.9}],
    "relations": [
        {"type": "IMPROVES_ON", "source": "A", "target": name, "confidence": 0.9}
        for name in ("B", "C", "D")
    ],
    "paper_links": [{"type": "USES", "target": name, "confidence": 0.9} for name in ("E", "F")],
}

CHEAP = ModelConfig("bulk")
STRONG = ModelConfig("smart", max_tokens=4000, temperature=None)


class FakeCache:
    def __init__(self):
        self.store: dict[str, ChunkExtraction] = {}

    def get(self, key):
        return self.store.get(key)

    def put(self, key, model, extraction):
        self.store.setdefault(key, extraction)

    def existing_keys(self, keys):
        return {k for k in keys if k in self.store}


class FakeClient:
    """Mimics GatewayClient.submit_and_wait_many: every job gets the next queued payload
    (a tool-call dict, or None for no tool call) as a finished job. Jobs of `fail_class`
    come back as a GatewayJobFailed instead. Every submitted job is kept in `requests`."""

    def __init__(self, payloads, fail_class=None):
        self.payloads = list(payloads)
        self.requests = []
        self.fail_class = fail_class

    def submit_and_wait_many(self, jobs, max_in_flight=20):
        results = []
        for job in jobs:
            self.requests.append(job)
            if job["request_class"] == self.fail_class:
                results.append(GatewayJobFailed("job dead: 400 tools not supported", {}))
                continue
            results.append({"status": "done", "result": completion(self.payloads.pop(0))})
        return results


def run(client, cache, text="Self-RAG improves on RAG.", fallback=None):
    return extract_chunk(
        text, runner=client, cache=cache, model=CHEAP, min_conf=0.5, fallback=fallback
    )


def test_cache_key_changes_with_model_text_and_version(monkeypatch):
    base = cache_key("text", "m")
    assert base == cache_key("text", "m")
    assert base != cache_key("text", "other-model")
    assert base != cache_key("other text", "m")
    assert base != cache_key("text", "m", paper_title="Some Paper")
    monkeypatch.setattr(extractor, "ONTOLOGY_VERSION", "v999")
    assert base != cache_key("text", "m")


def test_success_is_cleaned_and_cached():
    client, cache = FakeClient([VALID]), FakeCache()
    result = run(client, cache).extraction
    assert {e.name for e in result.entities} == {"Self-RAG", "RAG"}  # low-confidence dropped
    assert len(cache.store) == 1
    request = client.requests[0]
    assert request["tool_choice"]["function"]["name"] == extractor.EXTRACTION_TOOL_NAME


def test_cache_hit_makes_no_api_call():
    client, cache = FakeClient([VALID]), FakeCache()
    run(client, cache)
    run(client, cache)
    assert len(client.requests) == 1


def test_retry_sends_error_hint_then_succeeds():
    client, cache = FakeClient([INVALID, VALID]), FakeCache()
    result = run(client, cache).extraction
    assert result.relations
    retry_message = client.requests[1]["messages"][1]["content"]
    assert "previous answer was rejected" in retry_message


def test_missing_tool_call_is_retried():
    client, cache = FakeClient([None, VALID]), FakeCache()
    assert run(client, cache).extraction.relations


def test_all_attempts_fail_raises_and_caches_nothing():
    client, cache = FakeClient([INVALID, None, INVALID]), FakeCache()
    with pytest.raises(ExtractionError):
        run(client, cache)
    assert len(client.requests) == 3
    assert cache.store == {}


def test_estimate_skips_cached_chunks_and_prices_only_when_set():
    cache = FakeCache()
    chunks = [{"text": "a" * 400}, {"text": "b" * 400}]
    cache.store[cache_key(chunks[0]["text"], "m")] = ChunkExtraction()

    no_price = estimate_cost(
        chunks, cache=cache, model="m", price_in_per_mtok=None, price_out_per_mtok=None
    )
    assert no_price["chunks_to_extract"] == 1
    assert no_price["output_tokens"] == extractor.OUTPUT_TOKENS_PER_CHUNK
    assert no_price["usd"] is None

    priced = estimate_cost(
        chunks, cache=cache, model="m", price_in_per_mtok=1.0, price_out_per_mtok=2.0
    )
    assert priced["usd"] is not None and priced["usd"] > 0


def test_clean_answer_is_not_escalated():
    client, cache = FakeClient([VALID]), FakeCache()
    result = run(client, cache, fallback=STRONG)
    assert not result.escalated
    assert len(client.requests) == 1


def test_failed_cheap_model_escalates_and_caches_under_primary_key():
    client, cache = FakeClient([INVALID, INVALID, INVALID, VALID]), FakeCache()
    result = run(client, cache, fallback=STRONG)
    assert result.escalated and result.extraction.relations
    assert [r["request_class"] for r in client.requests] == ["bulk", "bulk", "bulk", "smart"]
    assert "temperature" not in client.requests[3]
    assert client.requests[3]["max_tokens"] == 4000

    again = run(client, cache, fallback=STRONG)  # re-run: served from cache, no calls
    assert again.from_cache and len(client.requests) == 4


def test_messy_answer_escalates():
    client, cache = FakeClient([MESSY, VALID]), FakeCache()
    result = run(client, cache, fallback=STRONG)
    assert result.escalated
    assert [r["request_class"] for r in client.requests] == ["bulk", "smart"]


def test_fallback_failure_keeps_cheap_answer():
    client, cache = FakeClient([MESSY, INVALID, INVALID, INVALID]), FakeCache()
    result = run(client, cache, fallback=STRONG)
    assert not result.escalated
    assert [e.name for e in result.extraction.entities] == ["A"]
    assert len(cache.store) == 1


def test_is_difficult_ignores_small_answers_and_duplicates():
    assert not is_difficult(Counter(unknown_endpoint=3), raw_count=3, drop_ratio=0.5)
    assert not is_difficult(Counter(duplicate=4), raw_count=5, drop_ratio=0.5)
    assert is_difficult(Counter(unknown_endpoint=3), raw_count=4, drop_ratio=0.5)


def test_paper_title_is_sent_with_every_chunk():
    client, cache = FakeClient([VALID]), FakeCache()
    extract_chunk(
        "Our method beats RAG.",
        runner=client,
        cache=cache,
        model=CHEAP,
        min_conf=0.5,
        paper_title="Self-RAG: Learning to Retrieve",
    )
    user_message = client.requests[0]["messages"][1]["content"]
    assert user_message.startswith("Paper title: Self-RAG: Learning to Retrieve")
    assert "Our method beats RAG." in user_message


def test_fallback_api_error_keeps_cheap_answer_instead_of_crashing():
    """Real failure seen in 3A ingest: the fallback model rejected the request (HTTP 400)."""
    # cheap answer is messy -> escalation is attempted; every "smart" job comes back dead
    client = FakeClient([MESSY], fail_class="smart")
    result = run(client, FakeCache(), fallback=STRONG)
    assert not result.escalated
    assert [e.name for e in result.extraction.entities] == ["A"]


def test_retries_and_escalation_use_new_idempotency_keys():
    """Gateway keys are tied to the request body: a retry (new error hint) or another
    request class is a different request, so each gets its own key."""
    client = FakeClient([INVALID, INVALID, INVALID, VALID])
    extract_chunk(
        "Self-RAG improves on RAG.",
        runner=client,
        cache=FakeCache(),
        model=CHEAP,
        min_conf=0.5,
        fallback=STRONG,
        chunk_id="2401.1:0",
    )
    base = extractor.idempotency_key("Self-RAG improves on RAG.", "2401.1:0")
    assert base.endswith(f":2401.1:0:{ONTOLOGY_VERSION}")
    assert [r["idempotency_key"] for r in client.requests] == [
        base,
        base + ":retry1",
        base + ":retry2",
        base + ":smart",
    ]
    assert all(r["feature"] == "kg-extraction" for r in client.requests)


def test_job_failure_counts_as_a_failed_chunk_not_a_crash():
    client = FakeClient([], fail_class="bulk")
    results = extractor.extract_chunks(
        [{"text": "x", "chunk_id": "a:0"}, {"text": "y", "chunk_id": "b:0"}],
        runner=client,
        cache=FakeCache(),
        model=CHEAP,
        min_conf=0.5,
    )
    assert all(isinstance(r, ExtractionError) for r in results)
    assert len(client.requests) == 2  # a dead job is not retried by us: the gateway did


# --- Cache keys from before the gateway switch -------------------------------------


def _chunk(text: str, title: str = "Paper") -> dict:
    return {"chunk_id": text[:8], "text": text, "title": title}


def test_migrate_legacy_keys_copies_old_entries_once():
    cache = FakeCache()
    old, fresh = _chunk("extracted before the gateway"), _chunk("never extracted")
    legacy = ChunkExtraction()
    cache.store[cache_key(old["text"], "gpt-4o-mini", old["title"])] = legacy

    assert extractor.migrate_legacy_keys([old, fresh], cache, "gpt-4o-mini", "bulk") == 1
    assert cache.store[cache_key(old["text"], "bulk", old["title"])] is legacy
    assert cache_key(fresh["text"], "bulk", fresh["title"]) not in cache.store
    # Idempotent: nothing left to copy on the next run.
    assert extractor.migrate_legacy_keys([old, fresh], cache, "gpt-4o-mini", "bulk") == 0


def test_migrate_legacy_keys_keeps_existing_new_entries():
    cache = FakeCache()
    chunk = _chunk("both keys exist")
    new = ChunkExtraction()
    cache.store[cache_key(chunk["text"], "bulk", chunk["title"])] = new
    cache.store[cache_key(chunk["text"], "gpt-4o-mini", chunk["title"])] = ChunkExtraction()

    assert extractor.migrate_legacy_keys([chunk], cache, "gpt-4o-mini", "bulk") == 0
    assert cache.store[cache_key(chunk["text"], "bulk", chunk["title"])] is new


@pytest.mark.parametrize("legacy", ["", "bulk"])
def test_migrate_legacy_keys_noop_without_a_distinct_legacy_model(legacy):
    cache = FakeCache()
    assert extractor.migrate_legacy_keys([_chunk("x")], cache, legacy, "bulk") == 0
    assert cache.store == {}
