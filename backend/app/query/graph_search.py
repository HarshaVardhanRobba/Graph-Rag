"""Part 2C: graph retrieval, the multi-hop path.

The model only chooses a template and names the entities in the question. Every Cypher
query is written by hand below; the only text ever substituted into a query is a node
label from the ontology and a hop count clamped to 1-3. Entity ids go in as parameters.

Flow: plan (2C.1) -> link mentions to node ids (2C.2) -> render (2C.3) -> run read-only
(2C.4) -> fallback neighbourhood search if anything comes up empty (2C.5) -> dedupe (2C.6).
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from backend.app.gateway_client import ChatGateway, GatewayUnavailable, tool_arguments
from backend.app.ontology import LLM_NODE_TYPES, NODE_TYPES, normalize_name

logger = logging.getLogger(__name__)

PLANNER_FEATURE, PLANNER_CLASS = "graph-plan", "fast"

# ---------------------------------------------------------------------------
# 2C.1.3 Templates. "params" maps each parameter to its node type (None = any type).
# A parameter named "method" is passed to Cypher as $method_id.
# ---------------------------------------------------------------------------
_FACTS = """
UNWIND rels AS r
WITH DISTINCT r
WHERE r IS NOT NULL
RETURN startNode(r).name AS src, labels(startNode(r))[0] AS src_label, type(r) AS rel,
       endNode(r).name AS dst, labels(endNode(r))[0] AS dst_label,
       coalesce(r.source_chunks, []) AS chunks
LIMIT $fact_limit
"""

TEMPLATES: dict[str, dict] = {
    "entity_neighborhood": {
        "description": "Everything within N hops of one entity. 'Tell me about X'.",
        "params": {"entity": None},
        "cypher": """
MATCH p = (n:__LABEL__ {id: $entity_id})-[*1..__HOPS__]-(m)
WHERE NONE(x IN nodes(p) WHERE x:Chunk)
WITH p LIMIT $path_limit
WITH relationships(p) AS rels
""",
    },
    "improvement_chain": {
        "description": "Chains of IMPROVES_ON around a method, in both directions.",
        "params": {"method": "Method"},
        "cypher": """
MATCH p = (m:Method {id: $method_id})-[:IMPROVES_ON*1..__HOPS__]-(x:Method)
WITH p LIMIT $path_limit
WITH relationships(p) AS rels
""",
    },
    "improvers_of_method": {
        "description": "Methods that improve on X, the papers proposing them, and what "
        "they were evaluated on.",
        "params": {"method": "Method"},
        "cypher": """
MATCH (m:Method {id: $method_id})<-[imp:IMPROVES_ON]-(better:Method)
OPTIONAL MATCH (paper:Paper)-[pr:PROPOSES]->(better)
OPTIONAL MATCH (better)-[ev:EVALUATED_ON]->(d:Dataset)
WITH [imp, pr, ev] AS rels LIMIT $path_limit
""",
    },
    "methods_on_dataset": {
        "description": "Methods evaluated on a dataset, the papers proposing them, and the "
        "paper that introduced the dataset.",
        "params": {"dataset": "Dataset"},
        "cypher": """
MATCH (d:Dataset {id: $dataset_id})
OPTIONAL MATCH (m:Method)-[ev:EVALUATED_ON]->(d)
OPTIONAL MATCH (paper:Paper)-[pr:PROPOSES]->(m)
OPTIONAL MATCH (origin:Paper)-[intro:INTRODUCES]->(d)
WITH [ev, pr, intro] AS rels LIMIT $path_limit
""",
    },
    # Added from a real miss (2C.9.4): "Which datasets was X evaluated on?" had no template.
    "method_evaluations": {
        "description": "Datasets a method was evaluated on, the metrics it was measured by, "
        "and the tasks it addresses.",
        "params": {"method": "Method"},
        "cypher": """
MATCH (m:Method {id: $method_id})
OPTIONAL MATCH (m)-[ev:EVALUATED_ON]->(d:Dataset)
OPTIONAL MATCH (m)-[mb:MEASURED_BY]->(x:Metric)
OPTIONAL MATCH (m)-[ad:ADDRESSES]->(t:Task)
WITH [ev, mb, ad] AS rels LIMIT $path_limit
""",
    },
    "shared_datasets": {
        "description": "Datasets two methods were both evaluated on.",
        "params": {"method_a": "Method", "method_b": "Method"},
        "cypher": """
MATCH (a:Method {id: $method_a_id})-[ea:EVALUATED_ON]->(d:Dataset)
      <-[eb:EVALUATED_ON]-(b:Method {id: $method_b_id})
WITH [ea, eb] AS rels LIMIT $path_limit
""",
    },
    "methods_for_task_on_dataset": {
        "description": "Methods that address a task and were evaluated on a dataset.",
        "params": {"task": "Task", "dataset": "Dataset"},
        "cypher": """
MATCH (t:Task {id: $task_id})<-[ad:ADDRESSES]-(m:Method)
      -[ev:EVALUATED_ON]->(d:Dataset {id: $dataset_id})
WITH [ad, ev] AS rels LIMIT $path_limit
""",
    },
    "author_methods": {
        "description": "An author's papers and the methods those papers propose.",
        "params": {"author": "Author"},
        "cypher": """
MATCH (a:Author {id: $author_id})-[au:AUTHORED]->(p:Paper)
OPTIONAL MATCH (p)-[pr:PROPOSES]->(m:Method)
WITH [au, pr] AS rels LIMIT $path_limit
""",
    },
}
for _template in TEMPLATES.values():
    _template["cypher"] = _template["cypher"].strip() + "\n" + _FACTS.strip()

NO_TEMPLATE = "none"
FALLBACK_TEMPLATE = "fallback_neighborhood"
ALL_PARAMS = sorted({p for t in TEMPLATES.values() for p in t["params"]})


# ---------------------------------------------------------------------------
# 2C.3 Render: only the label and the hop count are substituted as text
# ---------------------------------------------------------------------------
def clamp_hops(hops: int) -> int:
    return max(1, min(3, int(hops)))


def render_cypher(template: str, *, label: str | None = None, hops: int = 2) -> str:
    cypher = TEMPLATES[template]["cypher"]
    if "__LABEL__" in cypher:
        if label not in NODE_TYPES:  # 2C.3.3
            raise ValueError(f"label {label!r} is not in the ontology")
        cypher = cypher.replace("__LABEL__", label)
    return cypher.replace("__HOPS__", str(clamp_hops(hops)))  # 2C.3.2


# ---------------------------------------------------------------------------
# 2C.1 Plan: one forced tool call
# ---------------------------------------------------------------------------
def _menu() -> str:
    lines = []
    for name, template in TEMPLATES.items():
        params = ", ".join(f"{p} ({t or 'any type'})" for p, t in template["params"].items())
        lines.append(f"- {name}: {template['description']} Parameters: {params}.")
    return "\n".join(lines)


PLANNER_SYSTEM = f"""You plan graph queries over a knowledge graph of arXiv papers about
retrieval-augmented generation. Node types: Paper, Author, Method, Dataset, Task, Metric.

Choose the one template that answers the question, and fill every parameter it needs
with the entity name exactly as written in the question.

Templates:
{_menu()}

If no template fits, choose "{NO_TEMPLATE}" with no mentions. Never invent entities that
the question does not name."""

PLANNER_TOOL_NAME = "plan"
PLANNER_TOOL: dict = {
    "type": "function",
    "function": {
        "name": PLANNER_TOOL_NAME,
        "description": "Choose a graph query template and the entity mentions it needs.",
        "parameters": {
            "type": "object",
            "properties": {
                "template": {"type": "string", "enum": [*TEMPLATES, NO_TEMPLATE]},
                "mentions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "param": {"type": "string", "enum": ALL_PARAMS},
                            "name": {"type": "string"},
                        },
                        "required": ["param", "name"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["template", "mentions"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


class Plan(BaseModel):
    template: str
    mentions: dict[str, str]  # 2C.1.4: param -> name as written


def plan_question(question: str, *, gateway: ChatGateway, max_tokens: int) -> Plan:
    """Raises on any failure; the caller falls back (2C.8.2)."""
    response = gateway.chat(
        PLANNER_FEATURE,
        PLANNER_CLASS,
        [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": question},
        ],
        max_tokens=max_tokens,
        temperature=0,
        tools=[PLANNER_TOOL],
        tool_choice={"type": "function", "function": {"name": PLANNER_TOOL_NAME}},
    )
    arguments = tool_arguments(response)
    if arguments is None:
        raise ValueError("planner returned no tool call")
    raw = json.loads(arguments)
    if raw["template"] not in (*TEMPLATES, NO_TEMPLATE):
        raise ValueError(f"unknown template {raw['template']!r}")
    mentions = {m["param"]: m["name"].strip() for m in raw.get("mentions", []) if m["name"]}
    return Plan(template=raw["template"], mentions=mentions)


# ---------------------------------------------------------------------------
# Storage access, as a small interface so the logic is testable without databases
# ---------------------------------------------------------------------------
class GraphStore(Protocol):
    def run(self, cypher: str, params: dict) -> list[dict]: ...  # read-only
    def nearest(self, vector: list[float], labels: list[str], k: int) -> list[dict]: ...
    def by_ids(self, node_ids: list[str]) -> list[dict]: ...  # entity_vectors rows
    def aliases(self, labels: list[str]) -> list[dict]: ...  # {label, id, name, aliases}
    def authors(self) -> list[dict]: ...  # {id, name}


# ---------------------------------------------------------------------------
# 2C.2 Link: mention -> node id. Exact name first, then aliases, then embeddings.
# ---------------------------------------------------------------------------
@dataclass
class Link:
    param: str
    mention: str
    label: str
    node_id: str  # the id inside the label, e.g. "self rag"
    name: str
    score: float
    how: str  # exact | alias | embedding | author-exact | author-partial


def _split(node_key: str) -> tuple[str, str]:
    label, _, node = node_key.partition(":")
    return label, node


class Linker:
    def __init__(
        self, store: GraphStore, embed: Callable[[list[str]], list[list[float]]], min_score: float
    ) -> None:
        self.store = store
        self.embed = embed
        self.min_score = min_score

    def link_all(self, mentions: dict[str, str], params: dict[str, str | None]) -> list[Link]:
        """All or nothing (2C.2.4): returns [] if any parameter can't be linked."""
        links: list[Link] = []
        pending: list[tuple[str, str, list[str]]] = []  # param, mention, labels to embed-search
        for param, node_type in params.items():
            mention = mentions.get(param)
            if not mention:
                logger.info("no mention for parameter %s", param)
                return []
            if node_type == "Author":  # 2C.2.6: authors are not in entity_vectors
                link = self._link_author(param, mention)
                if link is None:
                    return []
                links.append(link)
                continue
            labels = [node_type] if node_type else list(LLM_NODE_TYPES)
            link = self._link_exact(param, mention, labels) or self._link_alias(
                param, mention, labels
            )
            if link:
                links.append(link)
            else:
                pending.append((param, mention, labels))

        if pending:  # one embedding call for every mention that needs it
            texts = [f"{label}: {mention}" for _, mention, labels in pending for label in labels]
            vectors = iter(self.embed(texts))
            for param, mention, labels in pending:
                best: Link | None = None
                for label in labels:  # 2C.2.2: untyped -> search each type, keep the best
                    hits = self.store.nearest(next(vectors), [label], 1)
                    if hits and (best is None or hits[0]["score"] > best.score):
                        _, node = _split(hits[0]["node_id"])
                        best = Link(
                            param,
                            mention,
                            label,
                            node,
                            hits[0]["name"],
                            hits[0]["score"],
                            "embedding",
                        )
                if best is None or best.score < self.min_score:  # 2C.2.3
                    logger.info("could not link %r (best %s)", mention, best)
                    return []
                links.append(best)
        return links

    def lookup(self, name: str, labels: list[str]) -> Link | None:
        """Exact name, then 1D alias. No embedding guess; used by the API's /entity."""
        return self._link_exact("name", name, labels) or self._link_alias("name", name, labels)

    def _link_exact(self, param: str, mention: str, labels: list[str]) -> Link | None:
        """2C.2.5 fix: an exact normalized-name match beats any embedding guess."""
        norm = normalize_name(mention)
        rows = {
            row["node_id"]: row
            for row in self.store.by_ids([f"{label}:{norm}" for label in labels])
        }
        for label in labels:
            row = rows.get(f"{label}:{norm}")
            if row:
                return Link(param, mention, label, norm, row["name"], 1.0, "exact")
        return None

    def _link_alias(self, param: str, mention: str, labels: list[str]) -> Link | None:
        """Names merged in 1D live on as aliases ("Retrieval-Augmented Generation" -> RAG)."""
        norm = normalize_name(mention)
        for row in self.store.aliases(labels):
            if any(normalize_name(alias) == norm for alias in row["aliases"]):
                return Link(param, mention, row["label"], row["id"], row["name"], 1.0, "alias")
        return None

    def _link_author(self, param: str, mention: str) -> Link | None:
        norm = normalize_name(mention)
        authors = self.store.authors()
        for author in authors:
            if author["id"] == norm:
                return Link(
                    param, mention, "Author", author["id"], author["name"], 1.0, "author-exact"
                )
        tokens = set(norm.split())
        partial = [a for a in authors if tokens and tokens <= set(a["id"].split())]
        if len(partial) == 1:  # "Lewis" -> the only author with that name; ambiguous = no link
            a = partial[0]
            return Link(param, mention, "Author", a["id"], a["name"], 0.9, "author-partial")
        return None


# ---------------------------------------------------------------------------
# 2C.6 Dedupe and cap
# ---------------------------------------------------------------------------
def dedupe_facts(facts: list[dict], limit: int) -> list[dict]:
    """Merge same (src, rel, dst) facts and union their chunk ids. The key includes labels,
    so two different nodes that share a name are not merged (2C.6.3). Facts with the most
    evidence are kept first when the list is cut to `limit` (2C.6.2)."""
    merged: dict[tuple, dict] = {}
    for fact in facts:
        key = (fact["src_label"], fact["src"], fact["rel"], fact["dst_label"], fact["dst"])
        if key in merged:
            merged[key]["chunks"] = sorted(set(merged[key]["chunks"]) | set(fact["chunks"]))
        else:
            merged[key] = {**fact, "chunks": sorted(set(fact["chunks"] or []))}
    ranked = sorted(merged.values(), key=lambda f: -len(f["chunks"]))  # stable: query order
    return ranked[:limit]


# ---------------------------------------------------------------------------
# 2C.7 The whole step
# ---------------------------------------------------------------------------
@dataclass
class GraphResult:
    facts: list[dict] = field(default_factory=list)
    template: str = NO_TEMPLATE  # the template used, or "fallback_neighborhood" (2C.5.4)
    planned: str | None = None  # what the planner chose, even if it then fell back
    links: list[Link] = field(default_factory=list)
    fallback_reason: str | None = None  # planner-error | none | unlinked | no-facts
    planner_error: str | None = None


class GraphSearch:
    def __init__(
        self,
        store: GraphStore,
        *,
        gateway: ChatGateway,
        planner_max_tokens: int,
        embed: Callable[[list[str]], list[list[float]]],
        link_min_score: float = 0.9,
        fallback_min_score: float = 0.48,
        hops: int = 2,
        path_limit: int = 200,
        fact_limit: int = 60,
        top_k: int = 5,
    ) -> None:
        self.store = store
        self.gateway = gateway
        self.planner_max_tokens = planner_max_tokens
        self.linker = Linker(store, embed, link_min_score)
        self.link_min_score = link_min_score
        self.fallback_min_score = fallback_min_score
        self.hops = clamp_hops(hops)
        self.path_limit = path_limit
        self.fact_limit = fact_limit
        self.top_k = top_k

    def _run(self, template: str, params: dict, label: str | None = None) -> list[dict]:
        cypher = render_cypher(template, label=label, hops=self.hops)
        return self.store.run(
            cypher, {**params, "path_limit": self.path_limit, "fact_limit": self.fact_limit}
        )

    def retrieve(
        self, question: str, question_vector: Callable[[], list[float]] | None = None
    ) -> GraphResult:
        result = GraphResult()
        try:
            plan = plan_question(
                question,
                gateway=self.gateway,
                max_tokens=self.planner_max_tokens,
            )
        except GatewayUnavailable:
            raise  # the answer call would fail too: let /ask return 503
        except Exception as exc:  # 2C.8.2: a failed plan goes to the fallback
            logger.warning("planner failed: %s", exc)
            result.planner_error = str(exc)
            return self._fallback(result, "planner-error", question_vector)

        result.planned = plan.template
        if plan.template == NO_TEMPLATE:  # 2C.1.5
            return self._fallback(result, "none", question_vector)

        template = TEMPLATES[plan.template]
        links = self.linker.link_all(plan.mentions, template["params"])
        if not links:  # 2C.2.4
            return self._fallback(result, "unlinked", question_vector)
        result.links = links

        params = {f"{link.param}_id": link.node_id for link in links}
        label = links[0].label if plan.template == "entity_neighborhood" else None
        facts = self._run(plan.template, params, label)
        if not facts:
            return self._fallback(result, "no-facts", question_vector)

        result.template = plan.template
        result.facts = dedupe_facts(facts, self.fact_limit)
        return result

    def _fallback(
        self,
        result: GraphResult,
        reason: str,
        question_vector: Callable[[], list[float]] | None,
    ) -> GraphResult:
        """2C.5: neighbourhoods of the entities nearest the whole question."""
        result.fallback_reason = reason
        result.template = FALLBACK_TEMPLATE
        if question_vector is None:
            return result
        k = min(3, self.top_k)
        labels = [*LLM_NODE_TYPES, "Paper"]  # 2C.5.5: papers can be starting points
        hits = self.store.nearest(question_vector(), labels, k)
        cutoff = self.fallback_min_score  # 2C.5.3: looser than linking
        facts: list[dict] = []
        for hit in hits:
            if hit["score"] < cutoff:
                continue
            label, node = _split(hit["node_id"])
            facts += self._run("entity_neighborhood", {"entity_id": node}, label)
        result.facts = dedupe_facts(facts, self.fact_limit)
        return result
