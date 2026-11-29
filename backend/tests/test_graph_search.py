import json
import re
from types import SimpleNamespace

import pytest

from backend.app.query.graph_search import (
    FALLBACK_TEMPLATE,
    PLANNER_SYSTEM,
    PLANNER_TOOL,
    TEMPLATES,
    GraphSearch,
    Linker,
    dedupe_facts,
    render_cypher,
)

WRITE_CLAUSES = ("CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP", "CALL")


# ---------------------------------------------------------------------------
# 2C.3 templates are read-only and render safely
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_are_read_only_and_use_every_parameter(name):
    cypher = render_cypher(name, label="Method", hops=2)
    for clause in WRITE_CLAUSES:
        assert not re.search(rf"\b{clause}\b", cypher, re.IGNORECASE), (name, clause)
    for param in TEMPLATES[name]["params"]:
        assert f"${param}_id" in cypher
    assert "$fact_limit" in cypher and "$path_limit" in cypher
    assert "__" not in cypher  # every placeholder replaced


def test_hops_are_clamped_and_labels_whitelisted():
    assert "*1..3]" in render_cypher("entity_neighborhood", label="Method", hops=99)
    assert "*1..1]" in render_cypher("entity_neighborhood", label="Method", hops=0)
    with pytest.raises(ValueError):
        render_cypher("entity_neighborhood", label="Method {id: 'x'}) DETACH DELETE (n", hops=2)


def test_planner_menu_and_enum_come_from_templates():
    enum = PLANNER_TOOL["function"]["parameters"]["properties"]["template"]["enum"]
    assert enum == [*TEMPLATES, "none"]
    for name in TEMPLATES:
        assert f"- {name}:" in PLANNER_SYSTEM


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
ENTITIES = {  # entity_vectors rows
    "Method:rag": "RAG",
    "Method:self rag": "Self-RAG",
    "Dataset:popqa": "PopQA",
    "Paper:2401.1": "Self-RAG: Learning to Retrieve",
}


class FakeStore:
    def __init__(self, nearest_scores=None, facts=None):
        self.nearest_scores = nearest_scores or {}  # node_id -> score for nearest()
        self.facts = facts if facts is not None else [fact("Self-RAG", "IMPROVES_ON", "RAG")]
        self.queries = []

    def run(self, cypher, params):
        self.queries.append((cypher, params))
        return list(self.facts)

    def nearest(self, vector, labels, k):
        hits = [
            {"node_id": n, "label": n.split(":")[0], "name": ENTITIES[n], "score": s}
            for n, s in self.nearest_scores.items()
            if n.split(":")[0] in labels
        ]
        return sorted(hits, key=lambda h: -h["score"])[:k]

    def by_ids(self, node_ids):
        return [
            {"node_id": n, "label": n.split(":")[0], "name": ENTITIES[n]}
            for n in node_ids
            if n in ENTITIES
        ]

    def aliases(self, labels):
        rows = [
            {
                "label": "Method",
                "id": "rag",
                "name": "RAG",
                "aliases": ["Retrieval-Augmented Generation"],
            }
        ]
        return [r for r in rows if r["label"] in labels]

    def authors(self):
        return [
            {"id": "akari asai", "name": "Akari Asai"},
            {"id": "patrick lewis", "name": "Patrick Lewis"},
            {"id": "mike lewis", "name": "Mike Lewis"},
        ]


def fact(src, rel, dst, chunks=("2401.1:0",), src_label="Method", dst_label="Method"):
    return {
        "src": src,
        "src_label": src_label,
        "rel": rel,
        "dst": dst,
        "dst_label": dst_label,
        "chunks": list(chunks),
    }


def embed(texts):
    return [[1.0, 0.0] for _ in texts]


def planner(template, mentions=None):
    payload = {
        "template": template,
        "mentions": [{"param": p, "name": n} for p, n in (mentions or {}).items()],
    }
    call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps(payload)))
    message = SimpleNamespace(tool_calls=[call])
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(message=message)])
            )
        )
    )


def search(store, client):
    return GraphSearch(
        store,
        client=client,
        planner_model="m",
        planner_max_tokens=300,
        embed=embed,
        link_min_score=0.6,
    )


# ---------------------------------------------------------------------------
# 2C.2 linking
# ---------------------------------------------------------------------------
def test_exact_name_beats_embeddings():
    linker = Linker(FakeStore(nearest_scores={"Method:rag": 0.99}), embed, 0.6)
    [link] = linker.link_all({"method": "self-rag"}, {"method": "Method"})
    assert (link.node_id, link.how) == ("self rag", "exact")


def test_alias_links_merged_names():
    linker = Linker(FakeStore(), embed, 0.6)
    [link] = linker.link_all({"method": "retrieval augmented generation"}, {"method": "Method"})
    assert (link.node_id, link.how) == ("rag", "alias")


def test_embedding_link_respects_cutoff():
    good = Linker(FakeStore(nearest_scores={"Method:rag": 0.7}), embed, 0.6)
    assert good.link_all({"method": "R.A.G. pipeline"}, {"method": "Method"})[0].how == "embedding"
    weak = Linker(FakeStore(nearest_scores={"Method:rag": 0.5}), embed, 0.6)
    assert weak.link_all({"method": "R.A.G. pipeline"}, {"method": "Method"}) == []


def test_untyped_parameter_searches_every_type():
    linker = Linker(FakeStore(nearest_scores={"Dataset:popqa": 0.8, "Method:rag": 0.7}), embed, 0.6)
    [link] = linker.link_all({"entity": "pop qa bench"}, {"entity": None})
    assert (link.label, link.node_id) == ("Dataset", "popqa")


def test_all_or_nothing_and_authors():
    linker = Linker(FakeStore(), embed, 0.6)
    assert (
        linker.link_all({"method_a": "Self-RAG"}, {"method_a": "Method", "method_b": "Method"})
        == []
    )
    assert linker.link_all({"author": "Asai"}, {"author": "Author"})[0].how == "author-partial"
    assert linker.link_all({"author": "Lewis"}, {"author": "Author"}) == []  # ambiguous


# ---------------------------------------------------------------------------
# 2C.5 - 2C.7 the whole step
# ---------------------------------------------------------------------------
def test_template_path_passes_ids_as_parameters():
    store = FakeStore()
    result = search(store, planner("improvers_of_method", {"method": "Self-RAG"})).retrieve("q")
    assert result.template == "improvers_of_method" and result.fallback_reason is None
    cypher, params = store.queries[0]
    assert params["method_id"] == "self rag" and "self rag" not in cypher


def test_neighborhood_uses_the_linked_label():
    store = FakeStore()
    search(store, planner("entity_neighborhood", {"entity": "PopQA"})).retrieve("q")
    assert "(n:Dataset {id: $entity_id})" in store.queries[0][0]


@pytest.mark.parametrize(
    ("client", "reason"),
    [
        (planner("none"), "none"),
        (planner("methods_on_dataset", {"dataset": "Unknown-Bench"}), "unlinked"),
        (
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **_: (_ for _ in ()).throw(RuntimeError("down"))
                    )
                )
            ),
            "planner-error",
        ),
    ],
)
def test_fallback_triggers(client, reason):
    store = FakeStore(
        nearest_scores={"Method:self rag": 0.9, "Paper:2401.1": 0.5, "Method:rag": 0.3}
    )
    vector_calls = []
    result = search(store, client).retrieve("q", lambda: vector_calls.append(1) or [1.0, 0.0])
    assert result.template == FALLBACK_TEMPLATE and result.fallback_reason == reason
    assert vector_calls == [1]
    # 0.9 and 0.5 pass the 0.48 cutoff; 0.3 does not
    started = [params["entity_id"] for _, params in store.queries]
    assert started == ["self rag", "2401.1"]


def test_no_facts_falls_back_and_no_vector_means_no_fallback_search():
    store = FakeStore(facts=[])
    result = search(store, planner("improvers_of_method", {"method": "Self-RAG"})).retrieve("q")
    assert result.fallback_reason == "no-facts" and result.facts == []


def test_dedupe_merges_chunks_ranks_by_evidence_and_caps():
    facts = [
        fact("A", "IMPROVES_ON", "B", ["c1"]),
        fact("C", "USES", "D", ["c1"]),
        fact("A", "IMPROVES_ON", "B", ["c2"]),
        fact("A", "IMPROVES_ON", "B", ["c2"], dst_label="Dataset"),  # same name, other label
    ]
    merged = dedupe_facts(facts, limit=2)
    assert merged[0]["chunks"] == ["c1", "c2"]
    assert len(merged) == 2
    assert len(dedupe_facts(facts, limit=10)) == 3
