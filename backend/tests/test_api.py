from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app.api import routes
from backend.app.api.jobs import JobStore
from backend.app.api.models import IngestRequest
from backend.app.main import create_app
from backend.app.query.answer import GeneratedAnswer  # noqa: F401  (shape reference)
from backend.app.query.graph_search import GraphResult
from backend.app.query.graphrag import AnswerResult
from backend.app.settings import Settings

FACT = {
    "src": "Self-RAG",
    "src_label": "Method",
    "rel": "IMPROVES_ON",
    "dst": "RAG",
    "dst_label": "Method",
    "chunks": ["a:0", "a:1", "a:2", "a:3"],
}


class FakeConn:
    def __init__(self, fail):
        self.fail = fail

    def __enter__(self):
        if self.fail:
            raise RuntimeError("postgres down")
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        return SimpleNamespace(scalar_one=lambda: 39)


class FakeStore:
    def __init__(self, neo4j_fails=False, facts=None):
        self.neo4j_fails, self.facts, self.queries = neo4j_fails, facts, []
        self.cleared = False

    def run(self, cypher, params):
        self.queries.append((cypher, params))
        if self.neo4j_fails:
            raise RuntimeError("neo4j down")
        if "count(n)" in cypher:
            return [{"n": 287}]
        if "properties(n)" in cypher:
            return [{"props": {"id": params["id"], "name": "RAG"}, "degree": 12}]
        return list(self.facts if self.facts is not None else [FACT])

    def nearest(self, vector, labels, k):
        hits = [
            {"node_id": "Method:rag", "label": "Method", "name": "RAG", "score": 0.81},
            {"node_id": "Method:self rag", "label": "Method", "name": "Self-RAG", "score": 0.7},
            {"node_id": "Task:qa", "label": "Task", "name": "QA", "score": 0.5},
        ]
        return [h for h in hits if h["label"] in labels][:k]

    def by_ids(self, node_ids):
        return [
            {"node_id": n, "label": "Method", "name": "Self-RAG"}
            for n in node_ids
            if n == "Method:self rag"
        ]

    def aliases(self, labels):
        return []

    def authors(self):
        return []

    def clear_cache(self):
        self.cleared = True


class FakePipeline:
    def __init__(self, settings, store=None, pg_fails=False, answer=None):
        self.settings = settings
        self.store = store or FakeStore()
        self.engine = SimpleNamespace(connect=lambda: FakeConn(pg_fails))
        self.driver = object()
        self.calls = []
        self._answer = answer

    def embed_one(self, text):
        return [1.0, 0.0]

    def embed_many(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def answer(self, question, **kwargs):
        self.calls.append((question, kwargs))
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


def answer_result():
    vector_hit = {"chunk_id": "v:0", "doc_id": "v", "text": "x" * 500, "score": 0.8}
    graph_hit = {"chunk_id": "a:0", "doc_id": "a", "text": "graph evidence", "score": None}
    return AnswerResult(
        answer="Self-RAG improves on RAG [a:0].",
        route="both",
        confidence=0.9,
        route_overridden=False,
        graph=GraphResult(facts=[FACT], template="improvers_of_method"),
        facts=[FACT],
        passages=[vector_hit],
        citations_ok=True,
        cited_ids=["a:0"],
        context_passages=[vector_hit, graph_hit],
        latency_ms={"total": 1234},
    )


def client_for(settings=None, **pipeline_kwargs):
    settings = settings or Settings(_env_file=None)
    app = create_app(with_lifespan=False)
    app.state.settings = settings
    app.state.pipeline = FakePipeline(settings, **pipeline_kwargs)
    app.state.jobs = JobStore()
    return TestClient(app), app


# ---------------------------------------------------------------------------
# health, auth, CORS
# ---------------------------------------------------------------------------
def test_health_ok_and_degraded():
    client, _ = client_for()
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["nodes"] == 287 and body["chunks"] == 39

    client, _ = client_for(store=FakeStore(neo4j_fails=True))
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["checks"]["postgres"] == "ok"


def test_api_key_protects_everything_but_health():
    client, _ = client_for(Settings(_env_file=None, api_key="s3cret"), answer=answer_result())
    assert client.get("/health").status_code == 200
    assert client.post("/ask", json={"question": "hi there"}).status_code == 401
    wrong = client.post("/ask", json={"question": "hi there"}, headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    ok = client.post("/ask", json={"question": "hi there"}, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200


def test_cors_allows_only_the_configured_origin():
    client, _ = client_for()
    preflight = {"Access-Control-Request-Method": "POST"}
    allowed = client.options("/ask", headers={"Origin": "http://localhost:8501", **preflight})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:8501"
    other = client.options("/ask", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers


# ---------------------------------------------------------------------------
# /ask
# ---------------------------------------------------------------------------
def test_ask_shapes_the_answer():
    client, app = client_for(answer=answer_result())
    body = client.post(
        "/ask", json={"question": "Which improve on RAG?", "top_k": 7, "hops": 3}
    ).json()
    assert app.state.pipeline.calls == [
        ("Which improve on RAG?", {"top_k": 7, "hops": 3, "verbose": False})
    ]
    assert body["template"] == "improvers_of_method" and body["citations"] == ["a:0"]
    assert body["facts"][0]["chunks"] == ["a:0", "a:1", "a:2"]  # up to 3 evidence ids
    # 3B.3.5: every passage the model saw, marked by where it came from, text previewed
    assert [(p["chunk_id"], p["source"]) for p in body["passages"]] == [
        ("v:0", "vector"),
        ("a:0", "graph"),
    ]
    assert len(body["passages"][0]["text"]) == 300 and body["passages"][1]["score"] is None


@pytest.mark.parametrize(
    "payload",
    [{"question": "x"}, {"question": "ok?", "top_k": 21}, {"question": "ok?", "hops": 0}],
)
def test_ask_validation_is_422(payload):
    client, _ = client_for(answer=answer_result())
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_errors_hide_details_unless_enabled():
    client, _ = client_for(answer=RuntimeError("password=hunter2 in connection string"))
    detail = client.post("/ask", json={"question": "boom?"}).json()["detail"]
    assert detail.startswith("internal error (ref ") and "hunter2" not in detail

    exposed, _ = client_for(
        Settings(_env_file=None, api_expose_errors=True), answer=RuntimeError("bad template")
    )
    assert "bad template" in exposed.post("/ask", json={"question": "boom?"}).json()["detail"]


# ---------------------------------------------------------------------------
# read endpoints
# ---------------------------------------------------------------------------
def test_graph_endpoint_validates_label_and_404s():
    client, app = client_for()
    assert client.get("/graph/rag", params={"label": "Method`) DELETE (x"}).status_code == 422
    ok = client.get("/graph/self rag", params={"label": "Method", "hops": 2}).json()
    assert ok["facts"][0]["rel"] == "IMPROVES_ON"
    cypher, params = app.state.pipeline.store.queries[-1]
    assert "(n:Method {id: $entity_id})" in cypher and params["entity_id"] == "self rag"

    empty, _ = client_for(store=FakeStore(facts=[]))
    assert empty.get("/graph/nothing", params={"label": "Method"}).status_code == 404


def test_entity_prefers_exact_name_and_lists_alternatives():
    client, _ = client_for()
    exact = client.get("/entity/self-rag").json()
    assert exact["match"]["how"] == "exact" and exact["match"]["id"] == "self rag"
    assert exact["degree"] == 12
    assert all(a["id"] != "self rag" for a in exact["alternatives"])

    guess = client.get("/entity/retrieval thing").json()
    assert guess["match"]["how"] == "embedding" and guess["match"]["id"] == "rag"
    assert len(guess["alternatives"]) == 2


def test_search_validation_and_entity_search(monkeypatch):
    client, _ = client_for()
    assert client.get("/search", params={"q": "rag", "label": "Method"}).status_code == 422
    bad = client.get("/search", params={"q": "rag", "target": "entities", "label": "Author"})
    assert bad.status_code == 422  # authors have no vectors
    body = client.get("/search", params={"q": "rag", "target": "entities", "label": "Task"}).json()
    assert [r["node_id"] for r in body["results"]] == ["Task:qa"]

    monkeypatch.setattr(
        routes,
        "find_top_chunks",
        lambda *a, **k: [{"chunk_id": "c:0", "doc_id": "c", "text": "y" * 400, "score": 0.77777}],
    )
    chunks = client.get("/search", params={"q": "rag"}).json()["results"]
    assert len(chunks[0]["text"]) == 300 and chunks[0]["score"] == 0.7778


def test_stats(monkeypatch):
    monkeypatch.setattr(routes, "graph_counts", lambda driver, db: ({"Method": 24}, {"USES": 13}))
    body = client_for()[0].get("/stats").json()
    assert body["nodes"] == {"Method": 24} and body["vectors"]["chunks"] == 39


# ---------------------------------------------------------------------------
# /ingest
# ---------------------------------------------------------------------------
def test_ingest_runs_in_background_and_reports(monkeypatch):
    monkeypatch.setattr(routes, "fetch_papers", lambda query, n: [{"id": "p1"}] * n)

    def fake_ingest(papers, max_chunks, log):
        log("corpus: 1 new papers")
        return {"papers_added": len(papers), "chunks_extracted": max_chunks}

    monkeypatch.setattr(routes, "ingest_papers", fake_ingest)
    client, app = client_for()
    started = client.post("/ingest", json={"query": "abs:rag", "max_papers": 2, "max_chunks": 4})
    assert started.status_code == 202 and started.json()["status"] == "queued"

    job = client.get(f"/ingest/{started.json()['job_id']}").json()
    assert job["status"] == "done" and job["result"] == {"papers_added": 2, "chunks_extracted": 4}
    assert "corpus: 1 new papers" in job["log"]
    assert app.state.pipeline.store.cleared  # author cache refreshed
    assert client.get("/ingest/unknown").status_code == 404


def test_ingest_limits_and_single_job():
    client, app = client_for()
    assert client.post("/ingest", json={"query": "rag", "max_papers": 26}).status_code == 422
    app.state.jobs.start(IngestRequest(query="busy"))  # an ingest already active
    assert client.post("/ingest", json={"query": "rag"}).status_code == 409


def test_failed_ingest_is_reported(monkeypatch):
    def broken(query, n):
        raise RuntimeError("arXiv unreachable")

    monkeypatch.setattr(routes, "fetch_papers", broken)
    client, _ = client_for()
    job_id = client.post("/ingest", json={"query": "rag"}).json()["job_id"]
    job = client.get(f"/ingest/{job_id}").json()
    assert job["status"] == "failed" and job["error"].startswith("internal error")
