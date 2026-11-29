"""Part 2: answer a question from the graph and the vector index.

graphrag_answer runs the steps in order:
    2A route -> 2B vector retrieval and/or 2C graph retrieval -> 2D/2E generate -> 2F log

2A is implemented here and in router.py. Retrieval (2B, 2C) and generation (2D/2E) are
passed in as functions, so each part can be built and tested on its own; until a part
exists, its function is None and contributes nothing.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from openai import OpenAI

from backend.app.query.router import chitchat_answer, route_question
from backend.app.settings import Settings, get_settings

# Retrieval returns plain dicts for now; 2B/2C will define their exact shape.
VectorRetriever = Callable[[str], list[dict]]  # question -> passages (2B)
GraphRetriever = Callable[[str], list[dict]]  # question -> facts (2C)
Generator = Callable[[str, list[dict], list[dict]], str]  # question, facts, passages (2D/2E)

NOTHING_FOUND = "I could not find anything relevant in the indexed papers."


@dataclass
class AnswerResult:
    answer: str
    route: str
    confidence: float
    route_overridden: bool
    route_error: str | None = None
    ran_vector: bool = False
    ran_graph: bool = False
    vector_fallback: bool = False  # 2A.5.5: graph route found nothing, vector ran too
    facts: list[dict] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)
    latency_ms: dict[str, int] = field(default_factory=dict)  # per step, for the 2F log


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def graphrag_answer(
    question: str,
    *,
    client: OpenAI,
    settings: Settings | None = None,
    vector_retrieve: VectorRetriever | None = None,
    graph_retrieve: GraphRetriever | None = None,
    generate: Generator | None = None,
    verbose: bool = False,
) -> AnswerResult:
    settings = settings or get_settings()
    started = time.perf_counter()

    # 2A: route first (2A.1.2)
    step = time.perf_counter()
    routed = route_question(
        question,
        client=client,
        model=settings.router_model,
        min_confidence=settings.router_min_confidence,
        max_tokens=settings.router_max_tokens,
    )
    result = AnswerResult(
        answer="",
        route=routed["route"],
        confidence=routed["confidence"],
        route_overridden=routed["overridden"],
        route_error=routed["error"],
    )
    result.latency_ms["route"] = _ms(step)
    if verbose:
        note = " (overridden to both)" if routed["overridden"] else ""
        print(f"route={routed['route']} confidence={routed['confidence']:.2f}{note}")

    # 2A.5.1 chitchat: no retrieval, one short reply
    if result.route == "chitchat":
        step = time.perf_counter()
        result.answer = chitchat_answer(
            question,
            client=client,
            model=settings.router_model,
            max_tokens=settings.chitchat_max_tokens,
        )
        result.latency_ms["chitchat"] = _ms(step)
        result.latency_ms["total"] = _ms(started)
        return result

    # 2A.5.2-4: which retrieval paths run
    if result.route in ("graph", "both") and graph_retrieve is not None:
        step = time.perf_counter()
        result.facts = graph_retrieve(question)
        result.ran_graph = True
        result.latency_ms["graph"] = _ms(step)

    run_vector = result.route in ("vector", "both")
    if result.route == "graph" and not result.facts:  # 2A.5.5 safety net
        run_vector = True
        result.vector_fallback = True
    if run_vector and vector_retrieve is not None:
        step = time.perf_counter()
        result.passages = vector_retrieve(question)
        result.ran_vector = True
        result.latency_ms["vector"] = _ms(step)

    # 2A.5.6: never answer from an empty context, and spend no model call on it
    if not result.facts and not result.passages:
        result.answer = NOTHING_FOUND
        result.latency_ms["total"] = _ms(started)
        return result

    if generate is None:
        raise NotImplementedError("answer generation (2D/2E) is not built yet")
    step = time.perf_counter()
    result.answer = generate(question, result.facts, result.passages)
    result.latency_ms["generate"] = _ms(step)
    result.latency_ms["total"] = _ms(started)
    return result
