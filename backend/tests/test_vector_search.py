from types import SimpleNamespace

import pytest

from backend.app.query.vector_search import (
    clamp_top_k,
    find_top_chunks,
    make_vector_retriever,
)


class FakeConn:
    def __init__(self, rows, log):
        self.rows, self.log = rows, log

    def execute(self, statement, params):
        self.log.append((str(statement), params))
        return SimpleNamespace(all=lambda: self.rows)


class FakeEngine:
    """Records every statement; the search query returns the given rows."""

    def __init__(self, rows):
        self.rows, self.log = rows, []

    def begin(self):
        engine = self

        class Transaction:
            def __enter__(self):
                return FakeConn(engine.rows, engine.log)

            def __exit__(self, *exc):
                return False

        return Transaction()


def row(chunk_id, score, entity_ids=None):
    return SimpleNamespace(
        chunk_id=chunk_id,
        paper_id=chunk_id.split(":")[0],
        text=f"text of {chunk_id}",
        entity_ids=entity_ids,
        score=score,
    )


ROWS = [row("2401.1:0", 0.82, ["Method:rag"]), row("2402.2:1", 0.41)]


def test_results_have_the_2b4_fields_best_first():
    passages = find_top_chunks(FakeEngine(ROWS), [0.1, 0.2], top_k=2)
    assert [p["chunk_id"] for p in passages] == ["2401.1:0", "2402.2:1"]
    assert passages[0] == {
        "chunk_id": "2401.1:0",
        "doc_id": "2401.1",
        "section": "",
        "text": "text of 2401.1:0",
        "entity_ids": ["Method:rag"],
        "score": 0.82,
    }
    assert passages[1]["entity_ids"] == []  # NULL from Postgres becomes []


def test_query_uses_cosine_distance_vector_literal_and_limit():
    engine = FakeEngine(ROWS)
    find_top_chunks(engine, [0.5, -1.0], top_k=3)
    (_, ef_params), (sql, params) = engine.log
    assert "<=>" in sql and "ORDER BY" in sql and "LIMIT :top_k" in sql
    assert params == {"query": "[0.5,-1]", "top_k": 3}


def test_ef_search_is_set_per_transaction_and_never_below_top_k():
    engine = FakeEngine(ROWS)
    find_top_chunks(engine, [0.1], top_k=5, ef_search=100)
    assert "set_config('hnsw.ef_search'" in engine.log[0][0]
    assert engine.log[0][1] == {"ef_search": "100"}

    engine = FakeEngine(ROWS)
    find_top_chunks(engine, [0.1], top_k=40, ef_search=10)
    assert engine.log[0][1] == {"ef_search": "40"}


def test_no_cutoff_by_default_and_optional_min_score():
    assert len(find_top_chunks(FakeEngine(ROWS), [0.1])) == 2  # weak match still returned
    kept = find_top_chunks(FakeEngine(ROWS), [0.1], min_score=0.5)
    assert [p["chunk_id"] for p in kept] == ["2401.1:0"]


def test_empty_table_returns_nothing():
    assert find_top_chunks(FakeEngine([]), [0.1]) == []


def test_top_k_is_clamped():
    assert clamp_top_k(5, 50) == 5
    assert clamp_top_k(500, 50) == 50
    with pytest.raises(ValueError):
        clamp_top_k(0, 50)


def test_retriever_passes_settings_through():
    engine = FakeEngine(ROWS)
    retrieve = make_vector_retriever(engine, top_k=500, max_top_k=50, ef_search=100)
    retrieve([0.1])
    assert engine.log[1][1]["top_k"] == 50
