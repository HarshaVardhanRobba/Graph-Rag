from sqlalchemy import Engine


def _schema_statements(embedding_dim: int) -> list[str]:
    dim = int(embedding_dim)
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        # Chunk text + embeddings. chunk_id looks like "2401.12345:0".
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id    TEXT PRIMARY KEY,
            paper_id    TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text        TEXT NOT NULL,
            embedding   vector({dim}),
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        "CREATE INDEX IF NOT EXISTS chunks_paper_id_idx ON chunks (paper_id)",
        # 1E.4.1: entity keys like "Method:self rag" the chunk mentions. ALTER, not part of
        # CREATE TABLE, so databases created before this column existed get it too.
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS entity_ids TEXT[] NOT NULL DEFAULT '{}'",
        """
        CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """,
        # One row per canonical graph node, embedded as "{label}: {name}".
        f"""
        CREATE TABLE IF NOT EXISTS entity_vectors (
            node_id    TEXT PRIMARY KEY,
            label      TEXT NOT NULL,
            name       TEXT NOT NULL,
            embedding  vector({dim}),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        "CREATE INDEX IF NOT EXISTS entity_vectors_label_idx ON entity_vectors (label)",
        """
        CREATE INDEX IF NOT EXISTS entity_vectors_embedding_hnsw
            ON entity_vectors USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """,
        # Key = hash(ontology_version, request class, title, text). `model` records the
        # model the gateway actually used, for auditing.
        """
        CREATE TABLE IF NOT EXISTS extraction_cache (
            cache_key        TEXT PRIMARY KEY,
            ontology_version TEXT NOT NULL,
            model            TEXT NOT NULL,
            result           JSONB NOT NULL,
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS routing_log (
            id               BIGSERIAL PRIMARY KEY,
            created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
            question         TEXT NOT NULL,
            route            TEXT NOT NULL,
            route_confidence REAL,
            template         TEXT,
            latency_ms       INTEGER,
            citation_status  TEXT,
            details          JSONB
        )
        """,
        "CREATE INDEX IF NOT EXISTS routing_log_created_at_idx ON routing_log (created_at)",
        # Step 6C: which gateway provider(s) answered and what the question cost, from the
        # X-Gateway-Provider / X-Gateway-Cost-USD headers (Phase 4: cost per question by
        # provider). ALTER, so databases created before these columns get them too.
        "ALTER TABLE routing_log ADD COLUMN IF NOT EXISTS gateway_provider TEXT",
        "ALTER TABLE routing_log ADD COLUMN IF NOT EXISTS gateway_cost_usd NUMERIC(12, 6)",
    ]


def ensure_schema_sync(engine: Engine, embedding_dim: int) -> None:
    """Create Postgres tables and HNSW cosine indexes if they do not exist. Safe every run."""
    with engine.begin() as conn:
        for statement in _schema_statements(embedding_dim):
            conn.exec_driver_sql(statement)
