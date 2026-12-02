"""The Part 2 query pipeline with its long-lived resources, shared by the API and the CLI.

Resources (gateway client, OpenAI embeddings client, SQLAlchemy engine, Neo4j driver) are
created once. The engine and the driver keep connection pools, so concurrent API requests
don't queue behind one connection, and dropped connections are replaced (3A.1.4).
"""

import json
import logging

from neo4j import Driver, GraphDatabase
from openai import OpenAI
from sqlalchemy import Engine, create_engine, text

from backend.app.embeddings import embed_query, embed_texts
from backend.app.gateway_client import ChatGateway, GatewayClient, track_usage
from backend.app.query.answer import GeneratedAnswer, generate_answer
from backend.app.query.graph_search import GraphSearch
from backend.app.query.graph_store import Neo4jPgGraphStore
from backend.app.query.graphrag import AnswerResult, graphrag_answer
from backend.app.query.vector_search import fetch_chunks, make_vector_retriever
from backend.app.settings import Settings

logger = logging.getLogger(__name__)


class QueryPipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        gateway: ChatGateway | None = None,
        client: OpenAI | None = None,
        engine: Engine | None = None,
        driver: Driver | None = None,
    ) -> None:
        self.settings = settings
        # Every chat call (router, plan, answer, chitchat) goes through the gateway.
        self.gateway = gateway or GatewayClient.from_settings(settings)
        # OpenAI is used for embeddings ONLY; OPENAI_API_KEY is not used for chat.
        self.client = client or OpenAI(api_key=settings.openai_api_key, max_retries=3, timeout=60.0)
        self.engine = engine or create_engine(
            settings.postgres_url,
            pool_pre_ping=True,  # replaces dropped connections
            connect_args={"connect_timeout": 10},
        )
        self.driver = driver or GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password)
        )
        self.store = Neo4jPgGraphStore(self.driver, settings.neo4j_database, self.engine)

    # -- building blocks, also used by the read endpoints ---------------------------------
    def embed_one(self, text: str) -> list[float]:
        s = self.settings
        return embed_query(self.client, text, s.openai_embedding_model, s.embedding_dim)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        s = self.settings
        return embed_texts(self.client, texts, s.openai_embedding_model, s.embedding_dim)

    def graph_search(self, *, top_k: int, hops: int) -> GraphSearch:
        s = self.settings
        return GraphSearch(
            self.store,
            gateway=self.gateway,
            planner_max_tokens=s.planner_max_tokens,
            embed=self.embed_many,
            link_min_score=s.entity_link_min_score,
            fallback_min_score=s.fallback_min_score,
            hops=hops,
            path_limit=s.path_limit,
            fact_limit=s.fact_limit,
            top_k=top_k,
        )

    def _generate(self, question: str, facts: list[dict], passages: list[dict]) -> GeneratedAnswer:
        s = self.settings
        return generate_answer(
            question,
            facts,
            passages,
            gateway=self.gateway,
            fetch_chunks=lambda ids: fetch_chunks(self.engine, ids),
            max_tokens=s.answer_max_tokens,
            temperature=s.answer_temperature,
            max_fact_chunks=s.max_fact_chunks,
            evidence_per_fact=s.fact_evidence_shown,
        )

    # -- the whole question ---------------------------------------------------------------
    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        hops: int | None = None,
        verbose: bool = False,
    ) -> AnswerResult:
        s = self.settings
        k = top_k or s.vector_top_k
        vector = make_vector_retriever(
            self.engine,
            top_k=k,
            max_top_k=s.max_top_k,
            ef_search=s.pg_ef_search,
            min_score=s.vector_min_score,
        )
        with track_usage() as calls:
            result = graphrag_answer(
                question,
                gateway=self.gateway,
                settings=s,
                embed_question=self.embed_one,
                vector_retrieve=vector,
                graph_retrieve=self.graph_search(top_k=k, hops=hops or s.graph_hops).retrieve,
                generate=self._generate,
                verbose=verbose,
            )
        result.gateway_calls = list(calls)
        self.log_route(question, result)
        return result

    def log_route(self, question: str, result: AnswerResult) -> None:
        """2F: one routing_log row per question, with the gateway's provider and cost, so
        evaluation can report cost per question by provider. Never fails the request."""
        try:
            write_routing_log(self.engine, question, result)
        except Exception:
            logger.exception("routing_log write failed")

    def close(self) -> None:
        self.driver.close()
        self.engine.dispose()


def gateway_summary(calls: list[dict]) -> tuple[str | None, float | None]:
    """(providers, total cost) over a question's gateway calls. Providers are the distinct
    ones in call order, comma-joined, e.g. "groq,gemini" when the answer failed over."""
    providers = list(dict.fromkeys(c["provider"] for c in calls if c.get("provider")))
    costs = [c["cost_usd"] for c in calls if c.get("cost_usd") is not None]
    return (",".join(providers) or None), (round(sum(costs), 6) if costs else None)


def write_routing_log(engine: Engine, question: str, result: AnswerResult) -> None:
    provider, cost = gateway_summary(result.gateway_calls)
    graph = result.graph
    citation_status = (
        None if result.citations_ok is None else ("ok" if result.citations_ok else "stripped")
    )
    details = {
        "overridden": result.route_overridden,
        "repaired": result.repaired,
        "redirected": result.redirected,
        "fallback_reason": graph.fallback_reason if graph else None,
        "gateway_calls": result.gateway_calls,  # per call: feature, class, provider, cost
    }
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO routing_log (question, route, route_confidence, template,
                    latency_ms, citation_status, details, gateway_provider, gateway_cost_usd)
                VALUES (:question, :route, :confidence, :template, :latency, :citations,
                    CAST(:details AS jsonb), :provider, :cost)
                """
            ),
            {
                "question": question,
                "route": result.route,
                "confidence": result.confidence,
                "template": graph.template if graph else None,
                "latency": result.latency_ms.get("total"),
                "citations": citation_status,
                "details": json.dumps(details),
                "provider": provider,
                "cost": cost,
            },
        )
