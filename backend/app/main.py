"""Part 3A: the FastAPI app. Startup wiring, CORS and the routers live here."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.jobs import JobStore
from backend.app.api.routes import protected, public
from backend.app.database.schema import ensure_schema_sync
from backend.app.query.pipeline import QueryPipeline
from backend.app.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@contextmanager
def _resources(app: FastAPI) -> Iterator[None]:
    """3A.1.1: one pipeline (pooled Postgres engine + Neo4j driver) for the app's life."""
    settings = get_settings()
    pipeline = QueryPipeline(settings)
    try:
        ensure_schema_sync(pipeline.engine, settings.embedding_dim)
        pipeline.driver.verify_connectivity()
    except Exception:
        pipeline.close()
        raise
    app.state.settings = settings
    app.state.pipeline = pipeline
    app.state.jobs = JobStore()
    try:
        yield
    finally:
        pipeline.close()


async def lifespan(app: FastAPI):
    with _resources(app):
        yield


def create_app(*, with_lifespan: bool = True) -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Graph RAG API",
        description="GraphRAG over arXiv papers: Neo4j knowledge graph + pgvector passages.",
        version="0.2.0",
        lifespan=lifespan if with_lifespan else None,
    )
    app.add_middleware(  # 3A.6.2: browsers only; the Streamlit app calls server-side
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
    app.include_router(public)
    app.include_router(protected)
    return app


app = create_app()
