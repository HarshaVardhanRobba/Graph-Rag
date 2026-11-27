from collections import Counter

import pytest
from pydantic import ValidationError

from backend.app.ontology import (
    ENTITY_RELS,
    EXTRACTION_SCHEMA,
    LLM_NODE_TYPES,
    NODE_TYPES,
    PAPER_LINKS,
    REL_TYPES,
    ChunkExtraction,
    Entity,
    PaperLink,
    Relation,
    clean_extraction,
    constraint_statements,
    entity_key,
    normalize_name,
)


def test_normalize_name():
    assert normalize_name("BERT-base") == "bert base"
    assert normalize_name("  GPT-3.5   Turbo ") == "gpt 3 5 turbo"
    assert entity_key("Method", "Self-RAG") == ("Method", "self rag")


def test_rel_types_are_consistent():
    assert set(REL_TYPES) == {"AUTHORED", *PAPER_LINKS, *ENTITY_RELS}
    for source, target in REL_TYPES.values():
        assert source in NODE_TYPES and target in NODE_TYPES


def test_pydantic_rejects_items_outside_ontology():
    with pytest.raises(ValidationError):
        Entity(type="Paper", name="x", confidence=0.9)  # metadata-only type
    with pytest.raises(ValidationError):
        Relation(type="AUTHORED", source="a", target="b", confidence=0.9)  # metadata-only rel
    with pytest.raises(ValidationError):
        Entity(type="Method", name="x", confidence=1.5)  # confidence out of range
    with pytest.raises(ValidationError):
        Entity(type="Method", name="   ", confidence=0.9)  # blank name


def test_clean_extraction_keeps_only_valid_items():
    raw = ChunkExtraction(
        entities=[
            Entity(type="Method", name="Self-RAG", confidence=0.9),
            Entity(type="Method", name="RAG", confidence=0.9),
            Entity(type="Dataset", name="PopQA", confidence=0.8),
            Entity(type="Task", name="open-domain QA", confidence=0.3),  # 6.1 low confidence
        ],
        relations=[
            # valid
            Relation(type="IMPROVES_ON", source="Self-RAG", target="RAG", confidence=0.9),
            # 6.1 low confidence
            Relation(type="EVALUATED_ON", source="Self-RAG", target="PopQA", confidence=0.4),
            # 6.2 wrong direction: Dataset -> Method
            Relation(type="EVALUATED_ON", source="PopQA", target="Self-RAG", confidence=0.9),
            # 6.3 unknown endpoint: never extracted
            Relation(type="IMPROVES_ON", source="Self-RAG", target="Atlas", confidence=0.9),
            # 6.3 unknown endpoint: its entity was dropped for low confidence
            Relation(type="ADDRESSES", source="Self-RAG", target="open-domain QA", confidence=0.9),
            # 6.4 self-loop (same name after normalizing)
            Relation(type="IMPROVES_ON", source="RAG", target="rag", confidence=0.9),
        ],
        paper_links=[
            PaperLink(type="PROPOSES", target="Self-RAG", confidence=0.95),  # valid
            PaperLink(type="INTRODUCES", target="PopQA", confidence=0.9),  # valid: a Dataset
            PaperLink(type="USES", target="PopQA", confidence=0.9),  # 6.5 not a Method
            PaperLink(type="INTRODUCES", target="RAG", confidence=0.9),  # 6.5 not a Dataset
            PaperLink(type="USES", target="BM25", confidence=0.9),  # unknown endpoint
        ],
    )

    cleaned, dropped = clean_extraction(raw)

    assert [(r.type, r.source, r.target) for r in cleaned.relations] == [
        ("IMPROVES_ON", "Self-RAG", "RAG")
    ]
    assert [(p.type, p.target) for p in cleaned.paper_links] == [
        ("PROPOSES", "Self-RAG"),
        ("INTRODUCES", "PopQA"),
    ]
    assert {e.name for e in cleaned.entities} == {"Self-RAG", "RAG", "PopQA"}
    assert dropped == Counter(
        low_confidence=2,
        wrong_type=1,
        unknown_endpoint=3,
        self_loop=1,
        paper_link_wrong_type=2,
    )


def test_generic_names_are_dropped_with_their_relations():
    raw = ChunkExtraction(
        entities=[
            Entity(type="Method", name="ETRAG", confidence=0.9),
            Entity(type="Metric", name="State-of-the-art results", confidence=0.9),
            Entity(type="Dataset", name="Natural Language Processing", confidence=0.9),
            Entity(type="Metric", name="F1", confidence=0.9),
        ],
        relations=[
            Relation(
                type="MEASURED_BY",
                source="ETRAG",
                target="state-of-the-art results",
                confidence=0.9,
            ),
            Relation(type="MEASURED_BY", source="ETRAG", target="F1", confidence=0.9),
        ],
    )
    cleaned, dropped = clean_extraction(raw)
    assert {e.name for e in cleaned.entities} == {"ETRAG", "F1"}
    assert [(r.source, r.target) for r in cleaned.relations] == [("ETRAG", "F1")]
    assert dropped == Counter(generic_name=2, unknown_endpoint=1)


def test_every_node_type_has_a_constraint():
    statements = constraint_statements()
    for label in NODE_TYPES:
        assert any(f"(n:{label})" in s and "n.id IS UNIQUE" in s for s in statements)
    assert any("(c:Chunk)" in s and "c.chunk_id IS UNIQUE" in s for s in statements)
    assert all("IF NOT EXISTS" in s for s in statements)


def test_schema_enums_match_ontology():
    props = EXTRACTION_SCHEMA["properties"]
    assert props["entities"]["items"]["properties"]["type"]["enum"] == list(LLM_NODE_TYPES)
    assert props["relations"]["items"]["properties"]["type"]["enum"] == list(ENTITY_RELS)
    assert props["paper_links"]["items"]["properties"]["type"]["enum"] == list(PAPER_LINKS)


def _objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from _objects(value)


def test_schema_is_strict_mode_compatible():
    # OpenAI strict mode: every object lists all its properties as required, no extras.
    for obj in _objects(EXTRACTION_SCHEMA):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
