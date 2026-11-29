import json
from types import SimpleNamespace

import pytest

from backend.app.query import router
from backend.app.query.answer import GeneratedAnswer
from backend.app.query.graph_search import GraphResult
from backend.app.query.graphrag import NOTHING_FOUND, graphrag_answer
from backend.app.query.router import CHITCHAT_FALLBACK, chitchat_answer, route_question
from backend.app.settings import Settings


class FakeClient:
    """Mimics client.chat.completions.create. Each queued item is a route payload (dict),
    None (no tool call), a string (a plain chat reply) or an Exception to raise."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            message = SimpleNamespace(content=item, tool_calls=None)
        elif item is None:
            message = SimpleNamespace(content="hello", tool_calls=None)
        else:
            call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps(item)))
            message = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def route(*responses, min_confidence=0.6):
    client = FakeClient(*responses)
    return route_question("q", client=client, model="m", min_confidence=min_confidence), client


# ---------------------------------------------------------------------------
# 2A.3 - 2A.4 the call and the confidence rule
# ---------------------------------------------------------------------------
def test_confident_route_is_kept_and_call_is_forced():
    result, client = route({"route": "graph", "confidence": 0.9})
    assert result == {
        "route": "graph",
        "confidence": 0.9,
        "overridden": False,
        "error": None,
        "search_query": "q",  # no rewrite returned: falls back to the question
    }
    request = client.requests[0]
    assert request["tool_choice"]["function"]["name"] == router.ROUTER_TOOL_NAME
    assert request["max_completion_tokens"] == 100
    assert request["messages"][1] == {"role": "user", "content": "q"}  # question only


@pytest.mark.parametrize("low_route", ["vector", "graph", "chitchat"])
def test_low_confidence_becomes_both_and_keeps_original_confidence(low_route):
    result, _ = route({"route": low_route, "confidence": 0.4})
    assert result["route"] == "both"
    assert result["confidence"] == 0.4  # 2A.4.5
    assert result["overridden"] is True


def test_low_confidence_both_is_not_marked_overridden():
    result, _ = route({"route": "both", "confidence": 0.3})
    assert result["route"] == "both" and result["overridden"] is False


def test_route_enum_matches_prompt_and_schema():
    enum = router.ROUTER_TOOL["function"]["parameters"]["properties"]["route"]["enum"]
    assert enum == list(router.ROUTES) == ["chitchat", "vector", "graph", "both"]
    for name in router.ROUTES:
        assert f"- {name}:" in router.ROUTER_SYSTEM


# ---------------------------------------------------------------------------
# 2A.6 fail safe: every failure becomes "both" with confidence 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        None,  # no tool call
        RuntimeError("API outage"),  # API error
        {"route": "web", "confidence": 0.9},  # value outside the enum
        {"route": "graph", "confidence": 1.7},  # confidence outside 0-1
    ],
)
def test_router_failures_fall_back_to_both(bad):
    result, _ = route(bad)
    assert result["route"] == "both"
    assert result["confidence"] == 0.0
    assert result["overridden"] is True
    assert result["error"]


def test_chitchat_reply_and_its_fallback():
    assert chitchat_answer("hi", client=FakeClient("Hello!"), model="m") == "Hello!"
    broken = FakeClient(RuntimeError("down"))
    assert chitchat_answer("hi", client=broken, model="m") == CHITCHAT_FALLBACK


# ---------------------------------------------------------------------------
# 2A.5 what each route triggers
# ---------------------------------------------------------------------------
class Spy:
    def __init__(self, returns):
        self.returns = returns
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return self.returns


FACTS = [{"fact": "Self-RAG IMPROVES_ON RAG"}]
PASSAGES = [{"chunk_id": "2401.00001:0"}]


def answer(route_payload, *, facts=FACTS, passages=PASSAGES, extra=()):
    client = FakeClient(route_payload, *extra)
    vector, graph = Spy(passages), Spy(GraphResult(facts=facts, template="t"))
    generate = Spy(GeneratedAnswer("generated answer", True, ["2401.00001:0"]))
    embed = Spy([0.1, 0.2])
    result = graphrag_answer(
        "q",
        client=client,
        settings=Settings(_env_file=None),
        embed_question=embed,
        vector_retrieve=vector,
        graph_retrieve=graph,
        generate=generate,
    )
    result.embed_spy = embed
    return result, vector, graph, generate


def test_chitchat_skips_all_retrieval():
    result, vector, graph, generate = answer(
        {"route": "chitchat", "confidence": 0.95}, extra=("Hi there!",)
    )
    assert result.answer == "Hi there!"
    assert (vector.calls, graph.calls, generate.calls) == (0, 0, 0)
    assert "chitchat" in result.latency_ms


def test_vector_route_runs_vector_only():
    result, vector, graph, generate = answer({"route": "vector", "confidence": 0.9})
    assert (vector.calls, graph.calls, generate.calls) == (1, 0, 1)
    assert result.answer == "generated answer"


def test_graph_route_runs_graph_only_when_it_finds_facts():
    result, vector, graph, _ = answer({"route": "graph", "confidence": 0.9})
    assert (vector.calls, graph.calls) == (0, 1)
    assert result.vector_fallback is False


def test_graph_route_with_no_facts_also_runs_vector():  # 2A.5.5
    result, vector, graph, generate = answer({"route": "graph", "confidence": 0.9}, facts=[])
    assert (vector.calls, graph.calls, generate.calls) == (1, 1, 1)
    assert result.vector_fallback is True


def test_both_route_runs_both():
    result, vector, graph, _ = answer({"route": "both", "confidence": 0.9})
    assert (vector.calls, graph.calls) == (1, 1)
    assert result.facts == FACTS and result.passages == PASSAGES


def test_nothing_found_makes_no_generation_call():  # 2A.5.6
    result, _, _, generate = answer({"route": "both", "confidence": 0.9}, facts=[], passages=[])
    assert result.answer == NOTHING_FOUND
    assert generate.calls == 0
    assert result.redirected  # still not a flat refusal
    assert "for example" in result.answer


def test_router_error_still_answers_through_both():
    result, vector, graph, _ = answer(RuntimeError("router down"))
    assert result.route == "both" and result.route_error
    assert (vector.calls, graph.calls) == (1, 1)


def test_unbuilt_retrievers_mean_nothing_found():
    result = graphrag_answer(
        "q",
        client=FakeClient({"route": "both", "confidence": 0.9}),
        settings=Settings(_env_file=None),
    )
    assert result.answer == NOTHING_FOUND


# ---------------------------------------------------------------------------
# 2B.1.5 the question is embedded at most once, and only when a vector search runs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("payload", "facts", "embeds"),
    [
        ({"route": "chitchat", "confidence": 0.9}, FACTS, 0),
        ({"route": "graph", "confidence": 0.9}, FACTS, 0),  # graph found facts: no vector
        ({"route": "graph", "confidence": 0.9}, [], 1),  # safety net ran vector
        ({"route": "vector", "confidence": 0.9}, FACTS, 1),
        ({"route": "both", "confidence": 0.9}, FACTS, 1),
    ],
)
def test_question_is_embedded_at_most_once(payload, facts, embeds):
    extra = ("Hi!",) if payload["route"] == "chitchat" else ()
    result, vector, _, _ = answer(payload, facts=facts, extra=extra)
    assert result.embed_spy.calls == embeds == result.embed_calls
    if embeds:
        assert "embed" in result.latency_ms


# ---------------------------------------------------------------------------
# search query rewrite: retrieval uses the cleaned query, the answer the original question
# ---------------------------------------------------------------------------
CHATTY = "Hey, I have important work. Can you explain GFM-RAG? Please cite sources!"


def test_router_returns_cleaned_search_query_and_falls_back_on_error():
    client = FakeClient({"route": "vector", "confidence": 0.9, "search_query": " GFM-RAG "})
    result = route_question(CHATTY, client=client, model="m")
    assert result["search_query"] == "GFM-RAG"
    assert "search_query" in router.ROUTER_TOOL["function"]["parameters"]["required"]

    failed = route_question(CHATTY, client=FakeClient(RuntimeError("down")), model="m")
    assert failed["search_query"] == CHATTY


def test_retrieval_uses_search_query_and_answer_uses_question():
    client = FakeClient({"route": "both", "confidence": 0.9, "search_query": "GFM-RAG"})
    embedded, planned, answered = [], [], []

    def graph(question, vector):
        planned.append(question)
        return GraphResult(facts=FACTS, template="t")

    def generate(question, facts, passages):
        answered.append(question)
        return GeneratedAnswer("GFM-RAG uses graphs [2401.00001:0].", True, ["2401.00001:0"])

    result = graphrag_answer(
        CHATTY,
        client=client,
        settings=Settings(_env_file=None),
        embed_question=lambda q: embedded.append(q) or [0.1],
        vector_retrieve=lambda vector: PASSAGES,
        graph_retrieve=graph,
        generate=generate,
    )
    assert embedded == ["GFM-RAG"] and planned == ["GFM-RAG"]
    assert answered == [CHATTY]  # the answer model sees the user's own wording
    assert result.search_query == "GFM-RAG"
