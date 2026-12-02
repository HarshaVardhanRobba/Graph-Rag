"""Part 2: answer a question from the graph and the vector index.

graphrag_answer runs the steps in order:
    2A route -> 2B vector retrieval and/or 2C graph retrieval -> 2D/2E generate -> 2F log

2A lives in router.py, 2B in vector_search.py. Retrieval (2B, 2C) and generation (2D/2E)
are passed in as functions, so each part can be built and tested on its own; until a part
exists, its function is None and contributes nothing.

The question is embedded at most once per request (2B.1.5): question_vector() computes it
on first use and every later caller reuses it.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from backend.app.gateway_client import ChatGateway
from backend.app.query.answer import GeneratedAnswer
from backend.app.query.graph_search import GraphResult
from backend.app.query.router import chitchat_answer, route_question
from backend.app.settings import Settings, get_settings

QuestionEmbedder = Callable[[str], list[float]]  # question -> unit vector (2B.1)
VectorRetriever = Callable[[list[float]], list[dict]]  # question vector -> passages (2B)
# question, lazy question vector (None if no embedder) -> facts and the template used (2C)
GraphRetriever = Callable[[str, Callable[[], list[float]] | None], GraphResult]
# question, facts, passages -> cited, verified answer (2D/2E, answer.py)
Generator = Callable[[str, list[dict], list[dict]], GeneratedAnswer]

# Used only when retrieval returns nothing at all (e.g. empty stores), so there is no
# context to cite. Still not a flat refusal: it says what the assistant can answer.
NOTHING_FOUND = (
    "That's a reasonable question, but I'm the assistant for the indexed arXiv papers on "
    "retrieval-augmented generation, and I found nothing in them related to it. I can "
    "answer questions about the methods, datasets, tasks, metrics and authors in those "
    'papers, for example: "Which methods improve on RAG?" or "Which datasets was a '
    'method evaluated on?"'
)


@dataclass
class AnswerResult:
    answer: str
    route: str
    confidence: float
    route_overridden: bool
    route_error: str | None = None
    search_query: str = ""  # what retrieval used; the answer model saw the question
    ran_vector: bool = False
    ran_graph: bool = False
    graph: GraphResult | None = None  # template, links and fallback reason, for 2F
    vector_fallback: bool = False  # 2A.5.5: graph route found nothing, vector ran too
    facts: list[dict] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)
    embed_calls: int = 0  # 2B.1.5: should never exceed 1
    citations_ok: bool | None = None  # 2E: None when no answer was generated
    cited_ids: list[str] = field(default_factory=list)
    repaired: bool = False  # 2E.3: a second answer call was needed
    redirected: bool = False  # papers didn't cover it; answered a related question
    context_passages: list[dict] = field(default_factory=list)  # what the model saw
    latency_ms: dict[str, int] = field(default_factory=dict)  # per step, for the 2F log
    # One record per gateway call: feature, request_class, provider, cost_usd (routing_log)
    gateway_calls: list[dict] = field(default_factory=list)


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def graphrag_answer(
    question: str,
    *,
    gateway: ChatGateway,
    settings: Settings | None = None,
    embed_question: QuestionEmbedder | None = None,
    vector_retrieve: VectorRetriever | None = None,
    graph_retrieve: GraphRetriever | None = None,
    generate: Generator | None = None,
    verbose: bool = False,
) -> AnswerResult:
    settings = settings or get_settings()
    started = time.perf_counter()
    cached_vector: list[list[float]] = []

    def question_vector() -> list[float]:
        """Embed the question on first use only; 2C's fallback will reuse it too."""
        if not cached_vector:
            assert embed_question is not None
            step = time.perf_counter()
            cached_vector.append(embed_question(result.search_query))
            result.embed_calls += 1
            result.latency_ms["embed"] = _ms(step)
        return cached_vector[0]

    # 2A: route first (2A.1.2)
    step = time.perf_counter()
    routed = route_question(
        question,
        gateway=gateway,
        min_confidence=settings.router_min_confidence,
        max_tokens=settings.router_max_tokens,
    )
    result = AnswerResult(
        answer="",
        route=routed["route"],
        confidence=routed["confidence"],
        route_overridden=routed["overridden"],
        route_error=routed["error"],
        search_query=routed["search_query"],
    )
    result.latency_ms["route"] = _ms(step)
    if verbose:
        note = " (overridden to both)" if routed["overridden"] else ""
        print(f"route={routed['route']} confidence={routed['confidence']:.2f}{note}")
        if routed["search_query"] != question:
            print(f"search query: {routed['search_query']!r}")

    # 2A.5.1 chitchat: no retrieval, one short reply
    if result.route == "chitchat":
        step = time.perf_counter()
        result.answer = chitchat_answer(
            question,
            gateway=gateway,
            max_tokens=settings.chitchat_max_tokens,
        )
        result.latency_ms["chitchat"] = _ms(step)
        result.latency_ms["total"] = _ms(started)
        return result

    # 2A.5.2-4: which retrieval paths run
    if result.route in ("graph", "both") and graph_retrieve is not None:
        step = time.perf_counter()
        result.graph = graph_retrieve(
            result.search_query, question_vector if embed_question is not None else None
        )
        result.facts = result.graph.facts
        result.ran_graph = True
        result.latency_ms["graph"] = _ms(step)
        if verbose:  # 2C.9.1
            links = ", ".join(
                f"{link.mention!r}->{link.label}:{link.node_id} ({link.how} {link.score:.2f})"
                for link in result.graph.links
            )
            reason = (
                f" fallback={result.graph.fallback_reason}" if result.graph.fallback_reason else ""
            )
            print(
                f"graph template={result.graph.template} planned={result.graph.planned}"
                f"{reason} links=[{links}] facts={len(result.facts)}"
            )

    run_vector = result.route in ("vector", "both")
    if result.route == "graph" and not result.facts:  # 2A.5.5 safety net
        run_vector = True
        result.vector_fallback = True
    if run_vector and vector_retrieve is not None and embed_question is not None:
        query_vector = question_vector()
        step = time.perf_counter()
        result.passages = vector_retrieve(query_vector)
        result.ran_vector = True
        result.latency_ms["vector"] = _ms(step)

    # 2A.5.6: never answer from an empty context, and spend no model call on it
    if not result.facts and not result.passages:
        result.answer = NOTHING_FOUND
        result.redirected = True
        result.latency_ms["total"] = _ms(started)
        return result

    if generate is None:
        raise NotImplementedError("answer generation (2D/2E) is not built yet")
    step = time.perf_counter()
    generated = generate(question, result.facts, result.passages)
    result.answer = generated.text
    result.citations_ok = generated.citations_ok
    result.cited_ids = generated.cited_ids
    result.repaired = generated.repaired
    result.redirected = generated.redirected
    if generated.context is not None:
        result.context_passages = generated.context.passages
    if verbose:
        flag = "" if generated.citations_ok else " (citation warning)"
        print(f"answer: {len(generated.cited_ids)} citations, repaired={generated.repaired}{flag}")
    result.latency_ms["generate"] = _ms(step)
    result.latency_ms["total"] = _ms(started)
    return result
