"""Part 2B: find the chunks most similar to the question (pgvector cosine search)."""

from collections.abc import Callable

from sqlalchemy import Engine, text

from backend.app.embeddings import vector_literal

# <=> is pgvector's cosine distance; score = 1 - distance, so 1.0 is a perfect match.
TOP_CHUNKS_SQL = text(
    """
    SELECT chunk_id, paper_id, text, entity_ids,
           1 - (embedding <=> CAST(:query AS vector)) AS score
    FROM chunks
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> CAST(:query AS vector)
    LIMIT :top_k
    """
)

# SET can't take bind parameters; set_config can. is_local=true: only this transaction.
EF_SEARCH_SQL = text("SELECT set_config('hnsw.ef_search', :ef_search, true)")


def clamp_top_k(top_k: int, max_top_k: int) -> int:
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    return min(top_k, max_top_k)


def find_top_chunks(
    engine: Engine,
    query_vector: list[float],
    *,
    top_k: int = 5,
    ef_search: int = 100,
    min_score: float | None = None,
) -> list[dict]:
    """Best first. Always up to top_k rows, however weak, unless min_score is set (2B.3.4)."""
    with engine.begin() as conn:
        # 2B.2.3: ef_search below top_k would cap the result count, so keep it >= top_k.
        conn.execute(EF_SEARCH_SQL, {"ef_search": str(max(ef_search, top_k))})
        rows = conn.execute(
            TOP_CHUNKS_SQL, {"query": vector_literal(query_vector), "top_k": top_k}
        ).all()

    passages = [
        {
            "chunk_id": row.chunk_id,
            "doc_id": row.paper_id,
            "section": "",  # 2B.4.1: abstracts have no sections
            "text": row.text,  # full text goes to the model; the API trims for display
            "entity_ids": list(row.entity_ids or []),  # 2B.4.2: link back to the graph
            "score": float(row.score),
        }
        for row in rows
    ]
    if min_score is not None:
        passages = [p for p in passages if p["score"] >= min_score]
    return passages


FETCH_CHUNKS_SQL = text(
    "SELECT chunk_id, paper_id, text, entity_ids FROM chunks WHERE chunk_id = ANY(:ids)"
)


def fetch_chunks(engine: Engine, chunk_ids: list[str]) -> list[dict]:
    """2D.2: full passages for chunk ids cited by graph facts, in the order asked for."""
    if not chunk_ids:
        return []
    with engine.connect() as conn:
        rows = {row.chunk_id: row for row in conn.execute(FETCH_CHUNKS_SQL, {"ids": chunk_ids})}
    return [
        {
            "chunk_id": rows[cid].chunk_id,
            "doc_id": rows[cid].paper_id,
            "section": "",
            "text": rows[cid].text,
            "entity_ids": list(rows[cid].entity_ids or []),
            "score": None,  # came from graph evidence, not from similarity
        }
        for cid in chunk_ids
        if cid in rows
    ]


def make_vector_retriever(
    engine: Engine,
    *,
    top_k: int,
    max_top_k: int,
    ef_search: int,
    min_score: float | None = None,
) -> Callable[[list[float]], list[dict]]:
    """The function graphrag_answer calls with the question's vector."""
    k = clamp_top_k(top_k, max_top_k)

    def retrieve(query_vector: list[float]) -> list[dict]:
        return find_top_chunks(
            engine, query_vector, top_k=k, ef_search=ef_search, min_score=min_score
        )

    return retrieve
