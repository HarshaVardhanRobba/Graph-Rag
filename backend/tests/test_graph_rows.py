import pytest

from backend.app.embeddings import vector_literal
from backend.app.ingest.graph_rows import build_graph_rows, entity_key, paper_url
from backend.app.ingest.graph_writer import edge_query, entity_query
from backend.app.ingest.resolve import Resolution
from backend.app.ingest.vector_writer import chunk_records, entity_records
from backend.app.ontology import ChunkExtraction, Entity, PaperLink, Relation

PAPERS = [
    {
        "id": "2401.00001",
        "title": "Self-RAG: Learning to Retrieve",
        "authors": ["Akari Asai", "Hannaneh Hajishirzi"],
        "date": "2024-01-01",
        "category": "cs.CL",
    }
]
CHUNKS = [
    {"chunk_id": "2401.00001:0", "doc_id": "2401.00001", "text": "chunk zero"},
    {"chunk_id": "2401.00001:1", "doc_id": "2401.00001", "text": "chunk one"},
]


def extraction(confidence: float, rag_name: str = "RAG") -> ChunkExtraction:
    return ChunkExtraction(
        entities=[
            Entity(type="Method", name="Self-RAG", confidence=0.9),
            Entity(type="Method", name=rag_name, confidence=0.9),
            Entity(type="Dataset", name="PopQA", confidence=0.9),
        ],
        relations=[
            # endpoint written in a different case than the entity: matched by normalized name
            Relation(type="IMPROVES_ON", source="self-rag", target=rag_name, confidence=confidence),
            Relation(type="EVALUATED_ON", source="Self-RAG", target="PopQA", confidence=0.8),
        ],
        paper_links=[PaperLink(type="PROPOSES", target="Self-RAG", confidence=0.95)],
    )


def resolution() -> Resolution:
    # 1D merged the expansion into "RAG".
    result = Resolution()
    for name in ("Self-RAG", "RAG", "PopQA"):
        label = "Dataset" if name == "PopQA" else "Method"
        result.mapping[(label, name)] = (label, name)
    result.mapping[("Method", "Retrieval-Augmented Generation")] = ("Method", "RAG")
    return result


def rows():
    extractions = {
        "2401.00001:0": extraction(0.6),
        "2401.00001:1": extraction(0.9, rag_name="Retrieval-Augmented Generation"),
    }
    return build_graph_rows(PAPERS, CHUNKS, extractions, resolution())


def test_metadata_nodes_and_authored_edges():
    result = rows()
    assert result.papers[0]["url"] == "https://arxiv.org/abs/2401.00001"
    assert result.authors == {
        "akari asai": "Akari Asai",
        "hannaneh hajishirzi": "Hannaneh Hajishirzi",
    }
    edge = result.edges[("AUTHORED", "Author", "akari asai", "Paper", "2401.00001")]
    assert edge.source_chunks == {"2401.00001:0"}  # chunk 0 lists the authors


def test_nodes_use_canonical_names_and_aliases():
    result = rows()
    assert result.nodes[("Method", "rag")] == {
        "name": "RAG",
        "aliases": ["Retrieval-Augmented Generation"],
    }
    assert ("Method", "retrieval augmented generation") not in result.nodes


def test_same_edge_from_two_chunks_unions_evidence_and_keeps_max_confidence():
    edge = rows().edges[("IMPROVES_ON", "Method", "self rag", "Method", "rag")]
    assert edge.source_chunks == {"2401.00001:0", "2401.00001:1"}
    assert edge.confidence == 0.9


def test_paper_links_start_at_the_chunk_paper():
    edge = rows().edges[("PROPOSES", "Paper", "2401.00001", "Method", "self rag")]
    assert edge.source_chunks == {"2401.00001:0", "2401.00001:1"}


def test_mentions_and_postgres_records_share_entity_keys():
    result = rows()
    assert result.mentions["2401.00001:1"] == {
        ("Method", "self rag"),
        ("Method", "rag"),
        ("Dataset", "popqa"),
    }
    records = {r["chunk_id"]: r for r in chunk_records(CHUNKS, result)}
    assert records["2401.00001:1"]["entity_ids"] == [
        "Dataset:popqa",
        "Method:rag",
        "Method:self rag",
    ]
    assert records["2401.00001:1"]["chunk_index"] == 1

    vectors = {r["node_id"] for r in entity_records(result)}
    assert vectors == {"Dataset:popqa", "Method:rag", "Method:self rag", "Paper:2401.00001"}
    assert entity_key("Method", "rag") == "Method:rag"


def test_failed_chunk_has_no_mentions_but_still_gets_a_record():
    result = build_graph_rows(PAPERS, CHUNKS, {"2401.00001:0": extraction(0.9)}, resolution())
    assert "2401.00001:1" not in result.mentions
    records = {r["chunk_id"]: r for r in chunk_records(CHUNKS, result)}
    assert records["2401.00001:1"]["entity_ids"] == []


def test_cypher_labels_come_only_from_the_ontology():
    assert "MERGE (n:`Method`" in entity_query("Method")
    assert "MERGE (s)-[r:`EVALUATED_ON`]->(t)" in edge_query("EVALUATED_ON", "Method", "Dataset")
    with pytest.raises(AssertionError):
        entity_query("Method`) DETACH DELETE (x")  # not a label: rejected before any Cypher
    with pytest.raises(AssertionError):
        edge_query("EVALUATED_ON", "Dataset", "Method")  # wrong direction for the ontology


def test_old_style_id_url_and_vector_literal():
    assert paper_url("cs_0112017") == "https://arxiv.org/abs/cs/0112017"
    assert vector_literal([0.5, -1.0]) == "[0.5,-1]"
