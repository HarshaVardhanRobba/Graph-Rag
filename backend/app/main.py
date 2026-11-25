from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.app.database.neo4j_db import Neo4jDatabase
from backend.app.database.postgres import PostgresDatabase
from backend.app.database.schema import ensure_schema
from backend.app.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    postgres = PostgresDatabase(settings.postgres_url)
    neo4j = Neo4jDatabase(
        settings.neo4j_uri,
        settings.neo4j_username,
        settings.neo4j_password,
        settings.neo4j_database,
    )

    try:
        await ensure_schema(postgres.engine, settings.embedding_dim)
        await neo4j.verify()
    except Exception:
        await neo4j.close()
        await postgres.dispose()
        raise

    app.state.settings = settings
    app.state.postgres = postgres
    app.state.neo4j = neo4j

    try:
        yield
    finally:
        await neo4j.close()
        await postgres.dispose()


app = FastAPI(
    title="Graph RAG API",
    description="Backend API for the Graph RAG application.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
async def root():
    return {"message": "Graph RAG API is running"}


@app.get("/health", tags=["Health"])
async def health_check():
    checks: dict[str, str] = {}

    try:
        async with app.state.postgres.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = f"error: {type(exc).__name__}"

    try:
        await app.state.neo4j.read("RETURN 1 AS ok")
        checks["neo4j"] = "ok"
    except Exception as exc:
        checks["neo4j"] = f"error: {type(exc).__name__}"

    healthy = all(value == "ok" for value in checks.values())
    body = {
        "status": "healthy" if healthy else "degraded",
        "service": "graph-rag-api",
        "checks": checks,
    }
    return JSONResponse(body, status_code=200 if healthy else 503)
