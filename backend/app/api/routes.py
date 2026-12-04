"""3A.3 - 3A.5: the endpoints. A thin layer: validate input, call the pipeline, shape output.

Endpoints are plain `def`: FastAPI runs them in a thread pool, which suits the synchronous
pipeline (gateway, OpenAI, SQLAlchemy and Neo4j clients are all sync here).
"""

import logging
import secrets
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.app.api.jobs import JobStore
from backend.app.api.models import (
    PREVIEW_CHARS,
    FactOut,
    IngestJob,
    IngestRequest,
    PassageOut,
    QuestionRequest,
    QuestionResponse,
)
from backend.app.gateway_client import GatewayUnavailable
from backend.app.ingest.fetch_arxiv import fetch_papers
from backend.app.ingest.loader import ingest_papers
from backend.app.ingest.verify import graph_counts
from backend.app.ontology import LLM_NODE_TYPES, NODE_TYPES
from backend.app.query.graph_search import Linker, dedupe_facts, render_cypher
from backend.app.query.pipeline import QueryPipeline
from backend.app.query.vector_search import find_top_chunks
from backend.app.settings import Settings

logger = logging.getLogger("api")

SEARCHABLE_LABELS = [*LLM_NODE_TYPES, "Paper"]  # labels that have entity vectors


# ---------------------------------------------------------------------------
# Dependencies (3A.1.2): tests override these
# ---------------------------------------------------------------------------
def get_pipeline(request: Request) -> QueryPipeline:
    return request.app.state.pipeline


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_jobs(request: Request) -> JobStore:
    return request.app.state.jobs


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """3A.6.3: off when API_KEY is unset (fine on localhost); on, a wrong key is a 401."""
    if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")


Pipeline = Annotated[QueryPipeline, Depends(get_pipeline)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]

public = APIRouter()
protected = APIRouter(dependencies=[Depends(require_api_key)])


def _internal_error(settings: Settings, exc: Exception) -> HTTPException:
    """3A.4.2: details go to the server log; the caller gets a reference id."""
    ref = uuid.uuid4().hex[:8]
    logger.exception("request failed (ref %s)", ref)
    detail = f"{type(exc).__name__}: {exc}" if settings.api_expose_errors else "internal error"
    return HTTPException(status_code=500, detail=f"{detail} (ref {ref})")


def _check_label(label: str, allowed: list[str]) -> str:
    """3A.3.1: labels reach Cypher as text, so only ontology labels pass."""
    if label not in allowed:
        raise HTTPException(status_code=422, detail=f"label must be one of {allowed}")
    return label


def _fact_out(fact: dict) -> FactOut:
    return FactOut(**{**fact, "chunks": list(fact["chunks"])[:3]})


# ---------------------------------------------------------------------------
# 3A.3 Read endpoints
# ---------------------------------------------------------------------------
@public.get("/", tags=["General"])
def root() -> dict:
    return {"message": "Graph RAG API is running", "docs": "/docs"}


@public.get("/health", tags=["Health"])
def health(pipeline: Pipeline) -> JSONResponse:
    checks: dict[str, str] = {}
    nodes = chunks = None
    try:
        nodes = pipeline.store.run("MATCH (n) RETURN count(n) AS n", {})[0]["n"]
        checks["neo4j"] = "ok"
    except Exception as exc:
        checks["neo4j"] = f"error: {type(exc).__name__}"
    try:
        with pipeline.engine.connect() as conn:
            chunks = conn.execute(text("SELECT count(*) FROM chunks")).scalar_one()
        checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = f"error: {type(exc).__name__}"
    healthy = all(value == "ok" for value in checks.values())
    body = {
        "status": "healthy" if healthy else "degraded",
        "service": "graph-rag-api",
        "checks": checks,
        "nodes": nodes,
        "chunks": chunks,
    }
    return JSONResponse(body, status_code=200 if healthy else 503)


@protected.get("/stats", tags=["Read"])
def stats(pipeline: Pipeline) -> dict:
    labels, relationships = graph_counts(pipeline.driver, pipeline.settings.neo4j_database)
    with pipeline.engine.connect() as conn:
        counts = {
            name: conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()
            for name, table in [
                ("chunks", "chunks"),
                ("entity_vectors", "entity_vectors"),
                ("questions_logged", "routing_log"),
            ]
        }
    return {"nodes": labels, "relationships": relationships, "vectors": counts}


@protected.get("/search", tags=["Read"])
def search(
    pipeline: Pipeline,
    q: Annotated[str, Query(min_length=2, max_length=500)],
    target: Literal["chunks", "entities"] = "chunks",
    label: str | None = None,
    top_k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> dict:
    if label is not None and target == "chunks":
        raise HTTPException(status_code=422, detail="label only applies to target=entities")
    vector = pipeline.embed_one(q)
    if target == "chunks":
        hits = find_top_chunks(
            pipeline.engine, vector, top_k=top_k, ef_search=pipeline.settings.pg_ef_search
        )
        results = [
            {
                "chunk_id": h["chunk_id"],
                "doc_id": h["doc_id"],
                "text": h["text"][:PREVIEW_CHARS],
                "score": round(h["score"], 4),
            }
            for h in hits
        ]
    else:
        labels = [_check_label(label, SEARCHABLE_LABELS)] if label else SEARCHABLE_LABELS
        results = [
            {**h, "score": round(h["score"], 4)}
            for h in pipeline.store.nearest(vector, labels, top_k)
        ]
    return {"query": q, "target": target, "results": results}


@protected.get("/graph/{node_id}", tags=["Read"])
def graph(
    pipeline: Pipeline,
    node_id: str,
    label: str,
    hops: Annotated[int, Query(ge=1, le=3)] = 1,
) -> dict:
    """3A.3.2: node_id is the normalized id ("self rag"), or an arXiv id for a Paper."""
    _check_label(label, list(NODE_TYPES))
    s = pipeline.settings
    cypher = render_cypher("entity_neighborhood", label=label, hops=hops)
    facts = pipeline.store.run(
        cypher, {"entity_id": node_id, "path_limit": s.path_limit, "fact_limit": s.fact_limit}
    )
    if not facts:
        raise HTTPException(status_code=404, detail=f"no facts around {label}:{node_id}")
    return {
        "node": {"label": label, "id": node_id},
        "hops": hops,
        "facts": [_fact_out(f) for f in dedupe_facts(facts, s.fact_limit)],
    }


@protected.get("/entity/{name}", tags=["Read"])
def entity(pipeline: Pipeline, name: str) -> dict:
    """Exact name or alias first; otherwise the nearest embedded entity. Also returns the
    next two matches, so a wrong guess is visible."""
    linker = Linker(pipeline.store, pipeline.embed_many, pipeline.settings.entity_link_min_score)
    nearest = pipeline.store.nearest(pipeline.embed_one(name), SEARCHABLE_LABELS, 3)
    exact = linker.lookup(name, SEARCHABLE_LABELS)
    if exact:
        match = {
            "label": exact.label,
            "id": exact.node_id,
            "name": exact.name,
            "score": 1.0,
            "how": exact.how,
        }
    elif nearest:
        top = nearest[0]
        match = {
            "label": top["label"],
            "id": top["node_id"].partition(":")[2],
            "name": top["name"],
            "score": round(top["score"], 4),
            "how": "embedding",
        }
    else:
        raise HTTPException(status_code=404, detail="no entities are indexed")

    label = _check_label(match["label"], list(NODE_TYPES))
    rows = pipeline.store.run(
        f"MATCH (n:`{label}` {{id: $id}}) RETURN properties(n) AS props, "
        "COUNT { (n)--() } AS degree",
        {"id": match["id"]},
    )
    alternatives = [
        {
            "label": h["label"],
            "id": h["node_id"].partition(":")[2],
            "name": h["name"],
            "score": round(h["score"], 4),
        }
        for h in nearest
        if h["node_id"] != f"{match['label']}:{match['id']}"
    ][:2]
    return {
        "match": match,
        "properties": rows[0]["props"] if rows else {},
        "degree": rows[0]["degree"] if rows else 0,
        "alternatives": alternatives,
    }


# ---------------------------------------------------------------------------
# 3A.4 Ask
# ---------------------------------------------------------------------------
@protected.post("/ask", tags=["Ask"], response_model=QuestionResponse)
def ask(body: QuestionRequest, pipeline: Pipeline, settings: SettingsDep) -> QuestionResponse:
    try:
        result = pipeline.answer(
            body.question, top_k=body.top_k, hops=body.hops, verbose=body.verbose
        )
    except GatewayUnavailable as exc:
        logger.warning("ask: LLM gateway unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The LLM gateway is unavailable right now. Please try again shortly.",
            headers={"Retry-After": "10"},
        ) from exc
    except Exception as exc:
        raise _internal_error(settings, exc) from exc

    vector_ids = {p["chunk_id"] for p in result.passages}
    seen = result.context_passages or result.passages  # 3B.3.5: everything the model saw
    return QuestionResponse(
        answer=result.answer,
        route=result.route,
        confidence=result.confidence,
        route_overridden=result.route_overridden,
        template=result.graph.template if result.graph else None,
        fallback_reason=result.graph.fallback_reason if result.graph else None,
        citations=result.cited_ids,
        citations_ok=result.citations_ok,
        repaired=result.repaired,
        redirected=result.redirected,
        facts=[_fact_out(f) for f in result.facts],
        passages=[
            PassageOut(
                chunk_id=p["chunk_id"],
                doc_id=p["doc_id"],
                text=p["text"][:PREVIEW_CHARS],
                score=p.get("score"),
                source="vector" if p["chunk_id"] in vector_ids else "graph",
            )
            for p in seen
        ],
        latency_ms=result.latency_ms,
    )


# ---------------------------------------------------------------------------
# 3A.5 Ingest
# ---------------------------------------------------------------------------
def _run_ingest(
    job_id: str, body: IngestRequest, jobs: JobStore, pipeline: QueryPipeline, settings: Settings
) -> None:
    try:
        jobs.update(job_id, status="fetching")
        papers = fetch_papers(body.query, body.max_papers)
        jobs.log(job_id, f"fetched {len(papers)} papers for {body.query!r}")
        jobs.update(job_id, status="ingesting")
        result = ingest_papers(
            papers, max_chunks=body.max_chunks, log=lambda line: jobs.log(job_id, line)
        )
        pipeline.store.clear_cache()  # new papers may bring new authors
        jobs.update(job_id, status="done", result=result)
    except Exception as exc:
        error = _internal_error(settings, exc)
        jobs.update(job_id, status="failed", error=str(error.detail))


@protected.post("/ingest", tags=["Ingest"], status_code=202, response_model=IngestJob)
def start_ingest(
    body: IngestRequest,
    background: BackgroundTasks,
    pipeline: Pipeline,
    settings: SettingsDep,
    jobs: Annotated[JobStore, Depends(get_jobs)],
) -> IngestJob:
    job = jobs.start(body)
    if job is None:
        raise HTTPException(status_code=409, detail="another ingest job is still running")
    background.add_task(_run_ingest, job.job_id, body, jobs, pipeline, settings)
    return job


@protected.get("/ingest/{job_id}", tags=["Ingest"], response_model=IngestJob)
def ingest_status(job_id: str, jobs: Annotated[JobStore, Depends(get_jobs)]) -> IngestJob:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job id (jobs reset on restart)")
    return job
