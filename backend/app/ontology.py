"""Graph ontology: the fixed node and relationship types the graph may contain.

Everything the LLM extracts is validated and cleaned against this module before
it is stored. Bump ONTOLOGY_VERSION whenever a type, relationship or rule here
changes: it is part of the extraction cache key, so a bump forces re-extraction.
"""

import re
import unicodedata
from collections import Counter
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field, StringConstraints

# v2: added INTRODUCES (Paper -> Dataset); PaperLink.method renamed to target.
# v3: tighter PROPOSES/INTRODUCES prompt rules; GENERIC_NAMES filter in cleaning.
ONTOLOGY_VERSION = "v3"
MIN_EXTRACT_CONF = 0.5

# ---------------------------------------------------------------------------
# 1B.1 Node types
# ---------------------------------------------------------------------------
LLMNodeType = Literal["Method", "Dataset", "Task", "Metric"]  # the LLM may create these
MetadataNodeType = Literal["Paper", "Author"]  # from arXiv metadata only

METADATA_NODE_TYPES: tuple[str, ...] = get_args(MetadataNodeType)
LLM_NODE_TYPES: tuple[str, ...] = get_args(LLMNodeType)
NODE_TYPES: tuple[str, ...] = METADATA_NODE_TYPES + LLM_NODE_TYPES

# ---------------------------------------------------------------------------
# 1B.2 Relationship types: each has one fixed (source label, target label)
# ---------------------------------------------------------------------------
PaperLinkType = Literal["PROPOSES", "USES", "INTRODUCES"]
EntityRelType = Literal["IMPROVES_ON", "EVALUATED_ON", "ADDRESSES", "FOR_TASK", "MEASURED_BY"]

PAPER_LINKS: tuple[str, ...] = get_args(PaperLinkType)
ENTITY_RELS: tuple[str, ...] = get_args(EntityRelType)

REL_TYPES: dict[str, tuple[str, str]] = {
    "AUTHORED": ("Author", "Paper"),  # metadata
    "PROPOSES": ("Paper", "Method"),  # LLM
    "USES": ("Paper", "Method"),  # LLM
    "INTRODUCES": ("Paper", "Dataset"),  # LLM: a dataset/benchmark the paper creates
    "IMPROVES_ON": ("Method", "Method"),  # LLM
    "EVALUATED_ON": ("Method", "Dataset"),  # LLM
    "ADDRESSES": ("Method", "Task"),  # LLM
    "FOR_TASK": ("Dataset", "Task"),  # LLM
    "MEASURED_BY": ("Method", "Metric"),  # LLM
}

# ---------------------------------------------------------------------------
# 1B.3 Extraction models: LLM output is validated, never trusted
# ---------------------------------------------------------------------------
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class Entity(BaseModel):
    type: LLMNodeType
    name: Name
    confidence: Confidence


class Relation(BaseModel):
    type: EntityRelType
    source: Name
    target: Name
    confidence: Confidence


class PaperLink(BaseModel):
    """A link from the current paper to an entity. The target's label comes from REL_TYPES."""

    type: PaperLinkType
    target: Name
    confidence: Confidence


class ChunkExtraction(BaseModel):
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    paper_links: list[PaperLink] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 1B.4 Extraction tool schema (hand-written, OpenAI strict function calling)
# ---------------------------------------------------------------------------
_CONFIDENCE = {
    "type": "number",
    "description": "0.0-1.0. How explicitly the text states this. Use < 0.5 for guesses.",
}
_REL_HELP = "; ".join(
    f"{rel}: {src} -> {dst}" for rel, (src, dst) in REL_TYPES.items() if rel in ENTITY_RELS
)

EXTRACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(LLM_NODE_TYPES)},
                    "name": {
                        "type": "string",
                        "description": "Name as written in the text, e.g. 'BERT' or 'SQuAD 2.0'.",
                    },
                    "confidence": _CONFIDENCE,
                },
                "required": ["type", "name", "confidence"],
                "additionalProperties": False,
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": list(ENTITY_RELS),
                        "description": f"Direction is fixed: {_REL_HELP}.",
                    },
                    "source": {"type": "string", "description": "Exact name of an entity above."},
                    "target": {"type": "string", "description": "Exact name of an entity above."},
                    "confidence": _CONFIDENCE,
                },
                "required": ["type", "source", "target", "confidence"],
                "additionalProperties": False,
            },
        },
        "paper_links": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": list(PAPER_LINKS),
                        "description": "PROPOSES: this paper introduces a new Method. "
                        "USES: this paper uses an existing Method. "
                        "INTRODUCES: this paper creates or releases a Dataset.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Exact name of a Method (PROPOSES, USES) or "
                        "Dataset (INTRODUCES) entity above.",
                    },
                    "confidence": _CONFIDENCE,
                },
                "required": ["type", "target", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["entities", "relations", "paper_links"],
    "additionalProperties": False,
}

EXTRACTION_TOOL_NAME = "record_extraction"
EXTRACTION_TOOL: dict = {
    "type": "function",
    "function": {
        "name": EXTRACTION_TOOL_NAME,
        "description": "Record the entities and relations stated in one chunk of a research paper.",
        "parameters": EXTRACTION_SCHEMA,
        "strict": True,
    },
}

# ---------------------------------------------------------------------------
# 1B.5 Name handling: shared by cleaning and resolution
# ---------------------------------------------------------------------------
_PUNCTUATION = re.compile(r"[^\w\s]")


def normalize_name(name: str) -> str:
    """'BERT-base' -> 'bert base'. Lowercase, punctuation to spaces, collapse whitespace."""
    text = unicodedata.normalize("NFKC", name).lower()
    text = _PUNCTUATION.sub(" ", text).replace("_", " ")
    return " ".join(text.split())


def entity_key(node_type: str, name: str) -> tuple[str, str]:
    """A node's identity before resolution: (type, normalized name)."""
    return (node_type, normalize_name(name))


# ---------------------------------------------------------------------------
# 1B.6 Cleaning rules
# ---------------------------------------------------------------------------
# Words the model returns as entity names even when the prompt forbids them. Stored in
# normalized form (see normalize_name). A hard filter, because prompt rules alone leak.
_FIELDS = {"nlp", "natural language processing", "machine learning", "deep learning", "ai"}
GENERIC_NAMES: dict[str, frozenset[str]] = {
    "Metric": frozenset(
        {
            "performance",
            "results",
            "state of the art",
            "state of the art results",
            "state of the art performance",
            "sota",
            "improvement",
            "improvements",
            "effectiveness",
            "efficiency",
            "quality",
        }
    ),
    "Task": frozenset({"evaluation", "generation", "text generation", *_FIELDS}),
    "Dataset": frozenset({"benchmark", "benchmarks", "dataset", "datasets", *_FIELDS}),
}

def clean_extraction(
    extraction: ChunkExtraction, min_conf: float = MIN_EXTRACT_CONF
) -> tuple[ChunkExtraction, Counter[str]]:
    """Drop items that break the ontology. Returns (clean extraction, drop reasons)."""
    dropped: Counter[str] = Counter()

    # Entities: drop low confidence; keep one per key (the most confident).
    entities: dict[tuple[str, str], Entity] = {}
    for entity in extraction.entities:
        if entity.confidence < min_conf:
            dropped["low_confidence"] += 1
            continue
        key = entity_key(entity.type, entity.name)
        if not key[1]:
            dropped["empty_name"] += 1
            continue
        if key[1] in GENERIC_NAMES.get(entity.type, frozenset()):
            dropped["generic_name"] += 1  # relations pointing at it then become unknown
            continue
        if key in entities:
            dropped["duplicate"] += 1
            if entity.confidence <= entities[key].confidence:
                continue
        entities[key] = entity

    known_names = {name for _, name in entities}

    def endpoint_problem(label: str, name: str) -> str | None:
        norm = normalize_name(name)
        if (label, norm) in entities:
            return None
        # Name exists with another label: wrong type or direction. Otherwise unknown.
        return "wrong_type" if norm in known_names else "unknown_endpoint"

    relations: list[Relation] = []
    seen_relations: set[tuple[str, str, str]] = set()
    for relation in extraction.relations:
        if relation.confidence < min_conf:
            dropped["low_confidence"] += 1
            continue
        source, target = normalize_name(relation.source), normalize_name(relation.target)
        if source == target:
            dropped["self_loop"] += 1
            continue
        source_label, target_label = REL_TYPES[relation.type]
        problem = endpoint_problem(source_label, relation.source) or endpoint_problem(
            target_label, relation.target
        )
        if problem:
            dropped[problem] += 1
            continue
        key = (relation.type, source, target)
        if key in seen_relations:
            dropped["duplicate"] += 1
            continue
        seen_relations.add(key)
        relations.append(relation)

    paper_links: list[PaperLink] = []
    seen_links: set[tuple[str, str]] = set()
    for link in extraction.paper_links:
        if link.confidence < min_conf:
            dropped["low_confidence"] += 1
            continue
        target_label = REL_TYPES[link.type][1]  # Method for PROPOSES/USES, Dataset for INTRODUCES
        problem = endpoint_problem(target_label, link.target)
        if problem:
            dropped["paper_link_wrong_type" if problem == "wrong_type" else problem] += 1
            continue
        key = (link.type, normalize_name(link.target))
        if key in seen_links:
            dropped["duplicate"] += 1
            continue
        seen_links.add(key)
        paper_links.append(link)

    cleaned = ChunkExtraction(
        entities=list(entities.values()), relations=relations, paper_links=paper_links
    )
    return cleaned, dropped


# ---------------------------------------------------------------------------
# 1B.7 Neo4j constraints
# ---------------------------------------------------------------------------
def constraint_statements() -> list[str]:
    """One uniqueness constraint per node type, plus Chunk.chunk_id. Safe to re-run."""
    statements = [
        f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        for label in NODE_TYPES
    ]
    statements.append(
        "CREATE CONSTRAINT chunk_chunk_id IF NOT EXISTS "
        "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE"
    )
    return statements