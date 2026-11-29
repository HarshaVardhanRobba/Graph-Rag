"""Part 1E.1 and 1E.3: write graph rows to Neo4j.

Every write is a MERGE, batched with UNWIND, so the whole load can be repeated.
Labels and relationship types are interpolated into Cypher (Neo4j can't parameterize
them), so each one is checked against the ontology first; values always go in as
parameters.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator

from neo4j import Driver, ManagedTransaction

from backend.app.ingest.graph_rows import GraphRows
from backend.app.ontology import LLM_NODE_TYPES, NODE_TYPES, REL_TYPES, constraint_statements

BATCH_SIZE = 500


def _batches(rows: list[dict], size: int = BATCH_SIZE) -> Iterator[list[dict]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _label(label: str) -> str:
    assert label in NODE_TYPES or label == "Chunk", f"unknown label {label!r}"
    return f"`{label}`"


def _write(driver: Driver, database: str, query: str, rows: list[dict]) -> None:
    def work(tx: ManagedTransaction, batch: list[dict]) -> None:
        tx.run(query, rows=batch).consume()

    with driver.session(database=database) as session:
        for batch in _batches(rows):
            session.execute_write(work, batch)


def setup_constraints(driver: Driver, database: str) -> None:
    """1B.7: one uniqueness constraint per node type. IF NOT EXISTS: safe every run."""
    with driver.session(database=database) as session:
        for statement in constraint_statements():
            session.run(statement).consume()


# ---------------------------------------------------------------------------
# 1E.1 Metadata nodes
# ---------------------------------------------------------------------------
PAPERS_QUERY = """
UNWIND $rows AS row
MERGE (p:Paper {id: row.id})
SET p.name = row.title, p.title = row.title, p.published = row.published,
    p.category = row.category, p.url = row.url
"""

AUTHORS_QUERY = """
UNWIND $rows AS row
MERGE (a:Author {id: row.id})
SET a.name = row.name
"""


def load_papers_and_authors(driver: Driver, database: str, rows: GraphRows) -> None:
    _write(driver, database, PAPERS_QUERY, rows.papers)
    authors = [{"id": author_id, "name": name} for author_id, name in rows.authors.items()]
    _write(driver, database, AUTHORS_QUERY, authors)


# ---------------------------------------------------------------------------
# 1E.3 Entities, relationships, chunks, mentions
# ---------------------------------------------------------------------------
def entity_query(label: str) -> str:
    return f"""
UNWIND $rows AS row
MERGE (n:{_label(label)} {{id: row.id}})
SET n.name = row.name, n.aliases = row.aliases
"""


def edge_query(relationship: str, source_label: str, target_label: str) -> str:
    # 1E.3.2: the group must match the ontology; MATCH on both ends means the edge is only
    # created when both nodes exist.
    assert REL_TYPES[relationship] == (source_label, target_label), relationship
    return f"""
UNWIND $rows AS row
MATCH (s:{_label(source_label)} {{id: row.source}})
MATCH (t:{_label(target_label)} {{id: row.target}})
MERGE (s)-[r:`{relationship}`]->(t)
SET r.confidence = row.confidence,
    r.source_chunks = coalesce(r.source_chunks, []) +
        [c IN row.source_chunks WHERE NOT c IN coalesce(r.source_chunks, [])]
"""


CHUNKS_QUERY = """
UNWIND $rows AS row
MERGE (c:Chunk {chunk_id: row.chunk_id})
SET c.doc_id = row.doc_id, c.chunk_index = row.chunk_index
WITH c, row
MATCH (p:Paper {id: row.doc_id})
MERGE (p)-[:HAS_CHUNK]->(c)
"""


def mentions_query(label: str) -> str:
    return f"""
UNWIND $rows AS row
MATCH (c:Chunk {{chunk_id: row.chunk_id}})
MATCH (n:{_label(label)} {{id: row.id}})
MERGE (c)-[:MENTIONS]->(n)
"""


def chunk_index(chunk_id: str) -> int:
    return int(chunk_id.rsplit(":", 1)[1])


def write_graph_rows(
    driver: Driver, database: str, rows: GraphRows, chunks: Iterable[dict]
) -> dict[str, int]:
    """Write everything except papers/authors (load_papers_and_authors does those first)."""
    counts: dict[str, int] = defaultdict(int)

    by_label: dict[str, list[dict]] = defaultdict(list)  # 1E.3.1
    for (label, node), props in rows.nodes.items():
        assert label in LLM_NODE_TYPES, label
        by_label[label].append({"id": node, **props})
    for label, entity_rows in sorted(by_label.items()):
        _write(driver, database, entity_query(label), entity_rows)
        counts[label] += len(entity_rows)

    by_group: dict[tuple[str, str, str], list[dict]] = defaultdict(list)  # 1E.3.2
    for (relationship, source_label, source, target_label, target), edge in rows.edges.items():
        by_group[(relationship, source_label, target_label)].append(
            {
                "source": source,
                "target": target,
                "confidence": edge.confidence,
                "source_chunks": sorted(edge.source_chunks),  # 1E.3.3
            }
        )
    for (relationship, source_label, target_label), edge_rows in sorted(by_group.items()):
        _write(driver, database, edge_query(relationship, source_label, target_label), edge_rows)
        counts[relationship] += len(edge_rows)

    chunk_rows = [  # 1E.3.4: every chunk, even one whose extraction failed
        {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "chunk_index": chunk_index(chunk["chunk_id"]),
        }
        for chunk in chunks
    ]
    _write(driver, database, CHUNKS_QUERY, chunk_rows)
    counts["Chunk"] = len(chunk_rows)

    mention_rows: dict[str, list[dict]] = defaultdict(list)  # 1E.3.5
    for chunk_id, nodes in rows.mentions.items():
        for label, node in nodes:
            mention_rows[label].append({"chunk_id": chunk_id, "id": node})
    for label, label_rows in sorted(mention_rows.items()):
        _write(driver, database, mentions_query(label), label_rows)
        counts["MENTIONS"] += len(label_rows)

    return dict(counts)


def reset_graph(driver: Driver, database: str) -> None:
    """1E.6.3 clean rebuild: delete every node and relationship. Constraints stay."""
    with driver.session(database=database) as session:
        session.run("MATCH (n) DETACH DELETE n").consume()  # fine at this graph's size
