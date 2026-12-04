"""Part 2A: route each question to chitchat, vector, graph or both.

The route decides which retrieval paths run. A wrong route costs latency (retrieval that
wasn't needed) or quality (retrieval that was needed but skipped), so the router fails
safe: low confidence or any error becomes "both".
"""

import json
import logging
from typing import Literal, TypedDict

from pydantic import BaseModel, Field

from backend.app.gateway_client import ChatGateway, GatewayUnavailable, text_of, tool_arguments

logger = logging.getLogger(__name__)

ROUTER_FEATURE, ROUTER_CLASS = "query-router", "fast"
CHITCHAT_FEATURE, CHITCHAT_CLASS = "chitchat", "fast"

Route = Literal["chitchat", "vector", "graph", "both"]
ROUTES: tuple[str, ...] = ("chitchat", "vector", "graph", "both")
SAFE_ROUTE: Route = "both"

# ---------------------------------------------------------------------------
# 2A.2 The four routes: this prompt is the contract
# ---------------------------------------------------------------------------
ROUTER_SYSTEM = """You route questions for a question-answering system over a knowledge graph
and a vector index built from arXiv paper abstracts about retrieval-augmented generation
(RAG). Pick exactly one route and say how confident you are.

Routes:
- chitchat: greetings, thanks, questions about the assistant itself, or anything not about
  the papers. Example: "Hi, how are you?"
- vector: definitions, what a paper says, single-fact lookups answered by reading text.
  Example: "What is retrieval-augmented generation?"
- graph: connections between entities (methods, datasets, tasks, metrics, papers,
  authors), multi-hop chains, comparisons, and lists or counts over relationships.
  Example: "Which methods improve on RAG?"
- both: you are unsure, or the question needs a relationship plus explanatory text.
  Example: "How does Self-RAG improve on RAG and why does it work?"

confidence is 0-1: how sure you are that this route is the best one. Use below 0.6 when
two routes seem equally right.

search_query: the question rewritten as a short search query for the papers. Keep every
technical term and entity name exactly as written; drop greetings, politeness, context
about the user, and instructions such as "give citations" or "be detailed". Example:
"Hey, I have important work, can you explain how Self-RAG differs from basic RAG? Please
cite sources." -> "how Self-RAG differs from basic RAG". For chitchat, repeat the message."""

# 2A.3.2-3: forced tool call, route is an enum, both fields required
ROUTER_TOOL_NAME = "route_question"
ROUTER_TOOL: dict = {
    "type": "function",
    "function": {
        "name": ROUTER_TOOL_NAME,
        "description": "Choose the retrieval route for the user's question.",
        "parameters": {
            "type": "object",
            "properties": {
                "route": {"type": "string", "enum": list(ROUTES)},
                "confidence": {"type": "number", "description": "0.0 to 1.0"},
                "search_query": {
                    "type": "string",
                    "description": "The question as a short search query, without filler.",
                },
            },
            "required": ["route", "confidence", "search_query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


class RouteDecision(BaseModel):
    route: Route
    confidence: float = Field(ge=0.0, le=1.0)
    search_query: str = ""


class RouteResult(TypedDict):
    route: Route  # the route that will run
    confidence: float  # the model's own number, even when the route was overridden (2A.4.5)
    overridden: bool  # True when the low-confidence rule or an error changed the route
    error: str | None
    # Used for retrieval (embedding, graph planning); the answer model still sees the
    # original question. Falls back to the question itself when empty or on any error.
    search_query: str


def route_question(
    question: str,
    *,
    gateway: ChatGateway,
    min_confidence: float = 0.6,
    max_tokens: int = 100,
) -> RouteResult:
    """2A.1.1: sees the question only, no chat history."""
    try:
        response = gateway.chat(
            ROUTER_FEATURE,
            ROUTER_CLASS,
            [
                {"role": "system", "content": ROUTER_SYSTEM},
                {"role": "user", "content": question},
            ],
            max_tokens=max_tokens,
            temperature=0,
            tools=[ROUTER_TOOL],
            tool_choice={"type": "function", "function": {"name": ROUTER_TOOL_NAME}},
        )
        arguments = tool_arguments(response)
        if arguments is None:  # 2A.6.2: no tool call is an error, not a crash
            raise ValueError("router returned no tool call")
        decision = RouteDecision.model_validate(json.loads(arguments))
    except GatewayUnavailable:
        raise  # the gateway is down: nothing after routing could run either (/ask -> 503)
    except Exception as exc:  # 2A.6.3: any other failure -> "both", confidence 0
        logger.warning("routing failed, using %r: %s", SAFE_ROUTE, exc)
        return {
            "route": SAFE_ROUTE,
            "confidence": 0.0,
            "overridden": True,
            "error": str(exc),
            "search_query": question,
        }

    search_query = decision.search_query.strip() or question

    if decision.confidence < min_confidence:  # 2A.4.2: applies to every route, chitchat too
        return {
            "route": SAFE_ROUTE,
            "confidence": decision.confidence,
            "overridden": decision.route != SAFE_ROUTE,
            "error": None,
            "search_query": search_query,
        }
    return {
        "route": decision.route,
        "confidence": decision.confidence,
        "overridden": False,
        "error": None,
        "search_query": search_query,
    }


# ---------------------------------------------------------------------------
# 2A.5.1 Chitchat reply: no retrieval
# ---------------------------------------------------------------------------
CHITCHAT_SYSTEM = """You are the assistant for a question-answering system over arXiv paper
abstracts about retrieval-augmented generation (RAG). Reply briefly and politely. If asked
what you can do, say you answer questions about the indexed papers: their methods,
datasets, tasks, metrics, authors, and how they relate. Do not answer research questions
from memory; invite the user to ask them so you can search the papers.

If the message asks about something outside those papers, never just refuse: say the
question is a reasonable one, explain that you are the assistant for arXiv papers on
retrieval-augmented generation, and suggest one concrete question about those papers they
could ask instead, introduced by "A question I can answer is:"."""

CHITCHAT_FALLBACK = (
    "Hi! I answer questions about the indexed arXiv papers on retrieval-augmented generation."
)


def chitchat_answer(question: str, *, gateway: ChatGateway, max_tokens: int = 200) -> str:
    try:
        response = gateway.chat(
            CHITCHAT_FEATURE,
            CHITCHAT_CLASS,
            [
                {"role": "system", "content": CHITCHAT_SYSTEM},
                {"role": "user", "content": question},
            ],
            max_tokens=max_tokens,
        )
        return text_of(response) or CHITCHAT_FALLBACK
    except Exception as exc:  # a failed greeting should never fail the request
        logger.warning("chitchat reply failed: %s", exc)
        return CHITCHAT_FALLBACK
