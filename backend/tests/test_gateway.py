"""Step 6C: the gateway client and every caller of it, against a respx-mocked gateway."""

import json
from types import SimpleNamespace

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from backend.app.api.jobs import JobStore
from backend.app.gateway_client import (
    GatewayBadRequest,
    GatewayClient,
    GatewayJobFailed,
    GatewayUnavailable,
    track_usage,
)
from backend.app.ingest import extractor
from backend.app.ingest.extractor import ModelConfig, cache_key, extract_chunks
from backend.app.main import create_app
from backend.app.ontology import ONTOLOGY_VERSION
from backend.app.query.pipeline import QueryPipeline, gateway_summary
from backend.app.query.router import route_question
from backend.app.settings import Settings
from backend.tests.fakes import completion

BASE = "http://gateway.test/v1"
KEY = "graph-rag-test-key"

VALID = {
    "entities": [
        {"type": "Method", "name": "Self-RAG", "confidence": 0.9},
        {"type": "Method", "name": "RAG", "confidence": 0.9},
    ],
    "relations": [
        {"type": "IMPROVES_ON", "source": "Self-RAG", "target": "RAG", "confidence": 0.9}
    ],
    "paper_links": [{"type": "PROPOSES", "target": "Self-RAG", "confidence": 0.95}],
}
CHUNK = {"text": "Self-RAG improves on RAG.", "chunk_id": "2401.00001:0", "title": "Self-RAG"}


@pytest.fixture
def gateway():
    client = GatewayClient(BASE, KEY)
    yield client
    client.close()


class MemoryCache:
    def __init__(self):
        self.rows: dict[str, tuple[str, object]] = {}

    def get(self, key):
        row = self.rows.get(key)
        return None if row is None else row[1]

    def put(self, key, model, extraction):
        self.rows.setdefault(key, (model, extraction))

    def existing_keys(self, keys):
        return {k for k in keys if k in self.rows}


def done_job(job_id, payload, model="llama-3.3-70b"):
    return {
        "job_id": job_id,
        "status": "done",
        "result": {**completion(payload), "model": model},
        "provider": "groq",
        "cost_usd": 0.0004,
    }


def extract(gateway, cache):
    return extract_chunks([CHUNK], runner=gateway, cache=cache, model=ModelConfig(), min_conf=0.5)


# ---------------------------------------------------------------------------
# Ingestion: deferrable jobs
# ---------------------------------------------------------------------------
@respx.mock
def test_extraction_submits_job_with_idempotency_key_and_parses_tool_call(gateway):
    submit = respx.post(f"{BASE}/jobs").mock(
        return_value=httpx.Response(202, json={"job_id": "j1", "status": "queued"})
    )
    poll = respx.get(f"{BASE}/jobs/j1").mock(
        return_value=httpx.Response(200, json=done_job("j1", VALID))
    )
    cache = MemoryCache()

    [result] = extract(gateway, cache)

    assert {e.name for e in result.extraction.entities} == {"Self-RAG", "RAG"}
    assert submit.call_count == 1 and poll.call_count == 1

    request = submit.calls[0].request
    expected_key = (
        f"{extractor.doc_hash(CHUNK['text'], CHUNK['title'])}:{CHUNK['chunk_id']}:"
        f"{ONTOLOGY_VERSION}"
    )
    assert request.headers["Idempotency-Key"] == expected_key
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.headers["X-Feature"] == "kg-extraction"
    assert request.headers["X-Request-Id"]
    body = json.loads(request.content)
    assert body["model"] == "bulk"
    # OpenAI tool format, same JSON schema
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "record_extraction",
                "description": extractor.EXTRACTION_TOOL["function"]["description"],
                "parameters": extractor.EXTRACTION_SCHEMA,
            },
        }
    ]
    assert body["tool_choice"] == {"type": "function", "function": {"name": "record_extraction"}}

    # cache key uses the request class; the row records the model that actually answered
    key = cache_key(CHUNK["text"], "bulk", CHUNK["title"])
    assert cache.rows[key][0] == "llama-3.3-70b"


@respx.mock
def test_rerun_with_same_doc_hash_hits_cache_and_submits_nothing(gateway):
    submit = respx.post(f"{BASE}/jobs").mock(
        return_value=httpx.Response(202, json={"job_id": "j1", "status": "queued"})
    )
    respx.get(f"{BASE}/jobs/j1").mock(return_value=httpx.Response(200, json=done_job("j1", VALID)))
    cache = MemoryCache()

    extract(gateway, cache)
    [again] = extract(gateway, cache)

    assert again.from_cache
    assert submit.call_count == 1  # the second run submitted nothing


@respx.mock
def test_validation_retry_gets_a_new_idempotency_key(gateway):
    submit = respx.post(f"{BASE}/jobs").mock(
        side_effect=[
            httpx.Response(202, json={"job_id": "j1", "status": "queued"}),
            httpx.Response(202, json={"job_id": "j2", "status": "queued"}),
        ]
    )
    bad = {"entities": [{"type": "Paper", "name": "x", "confidence": 0.9}]}
    respx.get(f"{BASE}/jobs/j1").mock(return_value=httpx.Response(200, json=done_job("j1", bad)))
    respx.get(f"{BASE}/jobs/j2").mock(return_value=httpx.Response(200, json=done_job("j2", VALID)))

    [result] = extract(gateway, MemoryCache())

    assert result.extraction.relations
    first, second = (c.request.headers["Idempotency-Key"] for c in submit.calls)
    assert second == first + ":retry1"


@respx.mock
def test_wait_for_job_polls_until_done_and_raises_on_dead(gateway):
    respx.get(f"{BASE}/jobs/j1").mock(
        side_effect=[
            httpx.Response(200, json={"job_id": "j1", "status": "running"}),
            httpx.Response(200, json=done_job("j1", VALID)),
        ]
    )
    assert gateway.wait_for_job("j1", poll_s=0)["status"] == "done"

    respx.get(f"{BASE}/jobs/j2").mock(
        return_value=httpx.Response(
            200, json={"job_id": "j2", "status": "dead", "error": "all providers failed"}
        )
    )
    with pytest.raises(GatewayJobFailed, match="all providers failed"):
        gateway.wait_for_job("j2", poll_s=0)


@respx.mock
def test_submit_and_wait_many_keeps_input_order_and_returns_job_errors(gateway):
    respx.post(f"{BASE}/jobs").mock(
        side_effect=lambda request: httpx.Response(
            202, json={"job_id": request.headers["Idempotency-Key"], "status": "queued"}
        )
    )
    respx.get(f"{BASE}/jobs/a").mock(return_value=httpx.Response(200, json=done_job("a", VALID)))
    respx.get(f"{BASE}/jobs/b").mock(
        return_value=httpx.Response(200, json={"job_id": "b", "status": "failed", "error": "x"})
    )
    jobs = [
        {"feature": "f", "request_class": "bulk", "messages": [], "idempotency_key": key}
        for key in ("a", "b")
    ]
    first, second = gateway.submit_and_wait_many(jobs, max_in_flight=1)
    assert first["job_id"] == "a"
    assert isinstance(second, GatewayJobFailed)


# ---------------------------------------------------------------------------
# Query pipeline: interactive calls
# ---------------------------------------------------------------------------
@respx.mock
def test_router_uses_fast_class_and_query_router_feature(gateway):
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=completion({"route": "graph", "confidence": 0.9, "search_query": "q"}),
            headers={"X-Gateway-Provider": "groq", "X-Gateway-Cost-USD": "0.000120"},
        )
    )
    with track_usage() as calls:
        result = route_question("Which methods improve on RAG?", gateway=gateway)

    assert result["route"] == "graph"
    request = route.calls[0].request
    assert json.loads(request.content)["model"] == "fast"
    assert request.headers["X-Feature"] == "query-router"
    assert request.headers["X-Request-Id"]
    assert calls == [
        {
            "feature": "query-router",
            "request_class": "fast",
            "provider": "groq",
            "cost_usd": 0.00012,
        }
    ]


@respx.mock
def test_each_call_gets_its_own_request_id(gateway):
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=completion("hi"))
    )
    gateway.chat("chitchat", "fast", [{"role": "user", "content": "hi"}])
    gateway.chat("chitchat", "fast", [{"role": "user", "content": "hi"}])
    first, second = (c.request.headers["X-Request-Id"] for c in route.calls)
    assert first != second


@respx.mock
@pytest.mark.parametrize(("status", "error"), [(503, GatewayUnavailable), (400, GatewayBadRequest)])
def test_chat_errors_are_typed(gateway, status, error):
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(status, json={"error": {"message": "nope"}})
    )
    with pytest.raises(error, match="nope"):
        gateway.chat("answer", "smart", [{"role": "user", "content": "q"}])


@respx.mock
def test_router_still_falls_back_to_both_on_a_bad_request(gateway):
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad"}})
    )
    assert route_question("q", gateway=gateway)["route"] == "both"


@respx.mock
def test_ask_returns_clean_503_when_the_gateway_is_unavailable(gateway):
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            503,
            json={"error": {"message": "all providers degraded"}},
            headers={"Retry-After": "10"},
        )
    )
    settings = Settings(_env_file=None)
    pipeline = QueryPipeline(
        settings,
        gateway=gateway,
        client=SimpleNamespace(),  # embeddings never run: routing fails first
        engine=SimpleNamespace(dispose=lambda: None),
        driver=SimpleNamespace(close=lambda: None),
    )
    app = create_app(with_lifespan=False)
    app.state.settings, app.state.pipeline, app.state.jobs = settings, pipeline, JobStore()

    response = TestClient(app).post("/ask", json={"question": "Which methods improve on RAG?"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "The LLM gateway is unavailable right now. Please try again shortly."
    }
    assert response.headers["Retry-After"] == "10"


def test_gateway_summary_joins_providers_and_sums_cost():
    calls = [
        {"provider": "groq", "cost_usd": 0.0001},
        {"provider": "gemini", "cost_usd": 0.002},
        {"provider": "groq", "cost_usd": None},
    ]
    assert gateway_summary(calls) == ("groq,gemini", 0.0021)
    assert gateway_summary([]) == (None, None)
