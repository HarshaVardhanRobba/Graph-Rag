"""Neo4j + Postgres implementation of the GraphStore interface used by graph_search.py."""

from neo4j import READ_ACCESS, Driver, ManagedTransaction
from sqlalchemy import Engine, text

from backend.app.embeddings import vector_literal

NEAREST_SQL = text(
    """
    SELECT node_id, label, name, 1 - (embedding <=> CAST(:query AS vector)) AS score
    FROM entity_vectors
    WHERE label = ANY(:labels) AND embedding IS NOT NULL
    ORDER BY embedding <=> CAST(:query AS vector)
    LIMIT :k
    """
)
BY_IDS_SQL = text("SELECT node_id, label, name FROM entity_vectors WHERE node_id = ANY(:ids)")
ALIASES_CYPHER = """
MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) AND size(coalesce(n.aliases, [])) > 0
RETURN labels(n)[0] AS label, n.id AS id, n.name AS name, n.aliases AS aliases
"""
AUTHORS_CYPHER = "MATCH (a:Author) RETURN a.id AS id, a.name AS name"


class Neo4jPgGraphStore:
    def __init__(self, driver: Driver, database: str, engine: Engine) -> None:
        self.driver = driver
        self.database = database
        self.engine = engine
        self._authors: list[dict] | None = None

    def run(self, cypher: str, params: dict) -> list[dict]:
        """2C.4.1: a read transaction in a read-access session. Neo4j rejects writes in it,
        but the real guard is that every template is hand-written and write-free."""

        def work(tx: ManagedTransaction) -> list[dict]:
            return tx.run(cypher, params).data()

        with self.driver.session(database=self.database, default_access_mode=READ_ACCESS) as s:
            return s.execute_read(work)

    def nearest(self, vector: list[float], labels: list[str], k: int) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                NEAREST_SQL, {"query": vector_literal(vector), "labels": labels, "k": k}
            ).mappings()
            return [{**row, "score": float(row["score"])} for row in rows]

    def by_ids(self, node_ids: list[str]) -> list[dict]:
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(BY_IDS_SQL, {"ids": node_ids}).mappings()]

    def aliases(self, labels: list[str]) -> list[dict]:
        return self.run(ALIASES_CYPHER, {"labels": labels})

    def clear_cache(self) -> None:
        """Call after an ingest: new papers may add authors."""
        self._authors = None

    def authors(self) -> list[dict]:
        if self._authors is None:  # small and static between loads: cache per store
            self._authors = self.run(AUTHORS_CYPHER, {})
        return self._authors
