"""Part 1E.5: compare Neo4j and Postgres after a load, and look for broken links.

The spec leaves this as a manual check; here it runs automatically and reports each check
as PASS or FAIL.
"""

from dataclasses import dataclass

from neo4j import Driver
from sqlalchemy import Engine, text

from backend.app.ontology import LLM_NODE_TYPES


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _neo4j(driver: Driver, database: str, query: str, **params) -> list[dict]:
    with driver.session(database=database) as session:
        return session.run(query, params).data()


def _pg(engine: Engine, query: str) -> list:
    with engine.connect() as conn:
        return list(conn.execute(text(query)))


def graph_counts(driver: Driver, database: str) -> tuple[dict[str, int], dict[str, int]]:
    labels = _neo4j(
        driver, database, "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n"
    )
    rels = _neo4j(driver, database, "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n")
    return (
        {row["label"]: row["n"] for row in labels},
        {row["type"]: row["n"] for row in rels},
    )


def verify_load(driver: Driver, database: str, engine: Engine) -> tuple[list[Check], dict]:
    labels, rels = graph_counts(driver, database)
    pg_chunks = _pg(engine, "SELECT count(*) FROM chunks")[0][0]
    pg_chunks_with_vectors = _pg(engine, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL")[
        0
    ][0]
    pg_entities = _pg(engine, "SELECT count(*) FROM entity_vectors")[0][0]
    pg_chunk_ids = {row[0] for row in _pg(engine, "SELECT chunk_id FROM chunks")}

    graph_entities = sum(labels.get(label, 0) for label in LLM_NODE_TYPES)
    graph_chunks = labels.get("Chunk", 0)
    papers = labels.get("Paper", 0)

    # 1E.5.4 every evidence id on every edge must exist as a Postgres chunk
    evidence = _neo4j(
        driver,
        database,
        "MATCH ()-[r]->() WHERE r.source_chunks IS NOT NULL "
        "UNWIND r.source_chunks AS chunk_id RETURN DISTINCT chunk_id",
    )
    missing_evidence = sorted({row["chunk_id"] for row in evidence} - pg_chunk_ids)

    # 1E.5.5 orphans
    orphan_entities = _neo4j(
        driver,
        database,
        "MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) AND NOT (:Chunk)-[:MENTIONS]->(n) "
        "RETURN labels(n)[0] AS label, n.name AS name LIMIT 20",
        labels=list(LLM_NODE_TYPES),
    )
    orphan_chunks = _neo4j(
        driver,
        database,
        "MATCH (c:Chunk) WHERE NOT (:Paper)-[:HAS_CHUNK]->(c) RETURN c.chunk_id AS id LIMIT 20",
    )

    checks = [
        Check(
            "chunks: Neo4j == Postgres",
            graph_chunks == pg_chunks,
            f"Neo4j {graph_chunks}, Postgres {pg_chunks}",
        ),
        Check(
            "every Postgres chunk has an embedding",
            pg_chunks_with_vectors == pg_chunks,
            f"{pg_chunks_with_vectors}/{pg_chunks}",
        ),
        Check(
            "entity_vectors == entity nodes + papers",
            pg_entities == graph_entities + papers,
            f"{pg_entities} vs {graph_entities} + {papers}",
        ),
        Check(
            "every source_chunks id exists in Postgres",
            not missing_evidence,
            f"{len(evidence)} ids checked, missing: {missing_evidence[:5]}",
        ),
        Check(
            "no entity without a MENTIONS edge",
            not orphan_entities,
            ", ".join(f"{r['label']}:{r['name']}" for r in orphan_entities) or "none",
        ),
        Check(
            "no chunk without a paper",
            not orphan_chunks,
            ", ".join(r["id"] for r in orphan_chunks) or "none",
        ),
    ]
    counts = {"nodes": labels, "relationships": rels}
    return checks, counts
