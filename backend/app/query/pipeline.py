"""The Part 2 query pipeline with its long-lived resources, shared by the API and the CLI.

Resources (OpenAI client, SQLAlchemy engine, Neo4j driver) are created once. The engine and
the driver keep connection pools, so concurrent API requests don't queue behind one
connection, and dropped connections are replaced (3A.1.4).
"""

from neo4j import Driver, GraphDatabase
from openai import OpenAI
from sqlalchemy import Engine, create_engine

from backend.app.embeddings import embed_query, embed_texts
from backend.app.query.answer import GeneratedAnswer, generate_answer
from backend.app.query.graph_search import GraphSearch
from backend.app.query.graph_store import Neo4jPgGraphStore
from backend.app.query.graphrag import AnswerResult, graphrag_answer
from backend.app.query.vector_search import fetch_chunks, make_vector_retriever
from backend.app.settings import Settings


class QueryPipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        client: OpenAI | None = None,
        engine: Engine | None = None,
        driver: Driver | None = None,
    ) -> None:
        self.settings = settings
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
            client=self.client,
            planner_model=s.planner_model or s.router_model,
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
            client=self.client,
            model=s.answer_model,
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
        return graphrag_answer(
            question,
            client=self.client,
            settings=s,
            embed_question=self.embed_one,
            vector_retrieve=vector,
            graph_retrieve=self.graph_search(top_k=k, hops=hops or s.graph_hops).retrieve,
            generate=self._generate,
            verbose=verbose,
        )

    def close(self) -> None:
        self.driver.close()
        self.engine.dispose()
