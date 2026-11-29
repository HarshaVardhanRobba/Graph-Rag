"""Part 1E.4: embed chunks and entities and upsert them into Postgres (pgvector).

Upserts keyed on chunk_id / node_id make a re-run update rows instead of duplicating them.
Embeddings are not cached (1E.6.2): every run re-embeds, which is cheap next to extraction.
"""

from collections.abc import Callable

from sqlalchemy import Engine, text

from backend.app.ingest.graph_rows import GraphRows, entity_key

Embedder = Callable[[list[str]], list[list[float]]]
CHUNK_EMBED_BATCH = 100  # 1E.4.2


def _vector_literal(vector: list[float]) -> str:
    """pgvector accepts '[0.1,0.2,...]' cast to vector; no driver adapter needed."""
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


CHUNK_UPSERT = text(
    """
    INSERT INTO chunks (chunk_id, paper_id, chunk_index, text, entity_ids, embedding)
    VALUES (:chunk_id, :paper_id, :chunk_index, :text, :entity_ids, CAST(:embedding AS vector))
    ON CONFLICT (chunk_id) DO UPDATE SET
        paper_id = EXCLUDED.paper_id,
        chunk_index = EXCLUDED.chunk_index,
        text = EXCLUDED.text,
        entity_ids = EXCLUDED.entity_ids,
        embedding = EXCLUDED.embedding
    """
)

ENTITY_UPSERT = text(
    """
    INSERT INTO entity_vectors (node_id, label, name, embedding)
    VALUES (:node_id, :label, :name, CAST(:embedding AS vector))
    ON CONFLICT (node_id) DO UPDATE SET
        label = EXCLUDED.label,
        name = EXCLUDED.name,
        embedding = EXCLUDED.embedding
    """
)


def chunk_records(chunks: list[dict], rows: GraphRows) -> list[dict]:
    """1E.4.1: each chunk with the sorted entity keys it mentions."""
    records = []
    for chunk in chunks:
        mentioned = rows.mentions.get(chunk["chunk_id"], set())
        records.append(
            {
                "chunk_id": chunk["chunk_id"],
                "paper_id": chunk["doc_id"],
                "chunk_index": int(chunk["chunk_id"].rsplit(":", 1)[1]),
                "text": chunk["text"],
                "entity_ids": sorted(entity_key(label, node) for label, node in mentioned),
            }
        )
    return records


def entity_records(rows: GraphRows) -> list[dict]:
    """1E.4.3: every graph entity plus every paper. The embedded text is "{label}: {name}",
    the same format question mentions use at query time, so both land in one space."""
    records = [
        {"node_id": entity_key(label, node), "label": label, "name": props["name"]}
        for (label, node), props in sorted(rows.nodes.items())
    ]
    records += [
        {"node_id": entity_key("Paper", paper["id"]), "label": "Paper", "name": paper["title"]}
        for paper in rows.papers
    ]
    return records


def store_chunks(engine: Engine, embed: Embedder, records: list[dict]) -> int:
    for start in range(0, len(records), CHUNK_EMBED_BATCH):
        batch = records[start : start + CHUNK_EMBED_BATCH]
        vectors = embed([record["text"] for record in batch])
        params = [
            {**record, "embedding": _vector_literal(vector)}
            for record, vector in zip(batch, vectors, strict=True)
        ]
        with engine.begin() as conn:
            conn.execute(CHUNK_UPSERT, params)
    return len(records)


def store_entities(engine: Engine, embed: Embedder, records: list[dict]) -> int:
    if not records:
        return 0
    vectors = embed([f"{record['label']}: {record['name']}" for record in records])
    params = [
        {**record, "embedding": _vector_literal(vector)}
        for record, vector in zip(records, vectors, strict=True)
    ]
    with engine.begin() as conn:
        conn.execute(ENTITY_UPSERT, params)
    return len(records)


def reset_vectors(engine: Engine) -> None:
    """1E.6.3 clean rebuild. The extraction cache is kept, so no LLM spend is repeated."""
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE chunks, entity_vectors"))
