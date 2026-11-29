"""Part 1E.1-1E.2: turn papers, extractions and the 1D resolution into graph rows.

Pure Python, no database access, so it is easy to test. graph_writer.py and
vector_writer.py write these rows to Neo4j and Postgres.
"""

from dataclasses import dataclass, field

from backend.app.ingest.resolve import Resolution, aliases_for
from backend.app.ontology import REL_TYPES, ChunkExtraction, normalize_name

NodeKey = tuple[str, str]  # (label, node id)
EdgeKey = tuple[
    str, str, str, str, str
]  # (relationship, source label, source id, target label, target id)


def node_id(name: str) -> str:
    """A node's id is its normalized canonical name (1E.2.1); Paper ids are arXiv ids."""
    return normalize_name(name)


def entity_key(label: str, node: str) -> str:
    """Shared key format: chunks.entity_ids, entity_vectors.node_id. "Method:self rag"."""
    return f"{label}:{node}"


def paper_url(paper_id: str) -> str:
    return f"https://arxiv.org/abs/{paper_id.replace('_', '/')}"  # undo the old-style id fix


@dataclass
class Edge:
    confidence: float
    source_chunks: set[str] = field(default_factory=set)


@dataclass
class GraphRows:
    papers: list[dict] = field(default_factory=list)
    authors: dict[str, str] = field(default_factory=dict)  # author id -> display name
    nodes: dict[NodeKey, dict] = field(default_factory=dict)  # -> {"name", "aliases"}
    edges: dict[EdgeKey, Edge] = field(default_factory=dict)
    mentions: dict[str, set[NodeKey]] = field(default_factory=dict)  # chunk_id -> nodes

    def add_edge(self, key: EdgeKey, confidence: float, chunk_id: str) -> None:
        """Same edge from several chunks: union the evidence, keep the highest confidence."""
        relationship, source_label, _, target_label, _ = key
        assert REL_TYPES[relationship] == (source_label, target_label), key
        edge = self.edges.setdefault(key, Edge(confidence))
        edge.confidence = max(edge.confidence, confidence)
        edge.source_chunks.add(chunk_id)


def build_graph_rows(
    papers: list[dict],
    chunks: list[dict],
    extractions: dict[str, ChunkExtraction],
    resolution: Resolution,
) -> GraphRows:
    rows = GraphRows()

    # 1E.1 metadata: papers, authors, AUTHORED (evidence = chunk 0, whose header lists them)
    for paper in papers:
        rows.papers.append(
            {
                "id": paper["id"],
                "title": paper["title"],
                "published": paper.get("date"),
                "category": paper.get("category"),
                "url": paper_url(paper["id"]),
            }
        )
        for author in paper["authors"]:
            author_id = node_id(author)
            if not author_id:
                continue
            rows.authors.setdefault(author_id, author)
            key = ("AUTHORED", "Author", author_id, "Paper", paper["id"])
            rows.add_edge(key, 1.0, f"{paper['id']}:0")

    # 1E.2.2 entity nodes, with aliases from 1D
    aliases = aliases_for(resolution)

    def canonical_node(label: str, raw_name: str) -> NodeKey:
        canonical = resolution.canonical(label, raw_name)
        key = (label, node_id(canonical))
        if key not in rows.nodes:
            rows.nodes[key] = {"name": canonical, "aliases": aliases.get((label, canonical), [])}
        return key

    doc_ids = {chunk["chunk_id"]: chunk["doc_id"] for chunk in chunks}
    for chunk_id, extraction in extractions.items():
        paper = doc_ids.get(chunk_id)
        if paper is None:
            continue

        # Relation endpoints are names as the model wrote them; cleaning matched them to the
        # chunk's entities by normalized name, so look them up the same way.
        local: dict[tuple[str, str], str] = {}
        mentioned: set[NodeKey] = set()
        for entity in extraction.entities:
            local[(entity.type, normalize_name(entity.name))] = entity.name
            mentioned.add(canonical_node(entity.type, entity.name))
        rows.mentions[chunk_id] = mentioned  # 1E.2.4

        def resolve_endpoint(
            label: str, name: str, local: dict[tuple[str, str], str] = local
        ) -> NodeKey:
            raw = local.get((label, normalize_name(name)), name)
            return canonical_node(label, raw)

        for relation in extraction.relations:  # 1E.2.3
            source_label, target_label = REL_TYPES[relation.type]
            _, source = resolve_endpoint(source_label, relation.source)
            _, target = resolve_endpoint(target_label, relation.target)
            if source == target:
                continue  # two names merged into one node in 1D: no self-loop
            key = (relation.type, source_label, source, target_label, target)
            rows.add_edge(key, relation.confidence, chunk_id)

        for link in extraction.paper_links:  # 1E.2.5: from the chunk's paper
            target_label = REL_TYPES[link.type][1]
            _, target = resolve_endpoint(target_label, link.target)
            key = (link.type, "Paper", paper, target_label, target)
            rows.add_edge(key, link.confidence, chunk_id)

    return rows
