"""Ask a question from the terminal, through the whole Part 2 pipeline.

Usage (from the project root, Docker running):
    uv run python -m backend.app.query.ask "Which methods improve on RAG?" -v
"""

import argparse
import logging
from contextlib import contextmanager

from neo4j import GraphDatabase
from openai import OpenAI
from sqlalchemy import create_engine

from backend.app.embeddings import embed_query, embed_texts
from backend.app.query.answer import generate_answer
from backend.app.query.graph_search import GraphSearch
from backend.app.query.graph_store import Neo4jPgGraphStore
from backend.app.query.graphrag import AnswerResult, graphrag_answer
from backend.app.query.vector_search import fetch_chunks, make_vector_retriever
from backend.app.settings import Settings, get_settings


@contextmanager
def pipeline(settings: Settings, top_k: int | None = None, hops: int | None = None):
    """Build every Part 2 dependency once; yields a function question -> AnswerResult."""
    client = OpenAI(api_key=settings.openai_api_key, max_retries=3, timeout=60.0)
    engine = create_engine(
        settings.postgres_url, pool_pre_ping=True, connect_args={"connect_timeout": 10}
    )
    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_username, settings.neo4j_password)
    )
    k = top_k or settings.vector_top_k

    def embed_many(texts: list[str]) -> list[list[float]]:
        return embed_texts(client, texts, settings.openai_embedding_model, settings.embedding_dim)

    graph = GraphSearch(
        Neo4jPgGraphStore(driver, settings.neo4j_database, engine),
        client=client,
        planner_model=settings.planner_model or settings.router_model,
        planner_max_tokens=settings.planner_max_tokens,
        embed=embed_many,
        link_min_score=settings.entity_link_min_score,
        fallback_min_score=settings.fallback_min_score,
        hops=hops or settings.graph_hops,
        path_limit=settings.path_limit,
        fact_limit=settings.fact_limit,
        top_k=k,
    )
    vector = make_vector_retriever(
        engine,
        top_k=k,
        max_top_k=settings.max_top_k,
        ef_search=settings.pg_ef_search,
        min_score=settings.vector_min_score,
    )

    def generate(question: str, facts: list[dict], passages: list[dict]):
        return generate_answer(
            question,
            facts,
            passages,
            client=client,
            model=settings.answer_model,
            fetch_chunks=lambda ids: fetch_chunks(engine, ids),
            max_tokens=settings.answer_max_tokens,
            temperature=settings.answer_temperature,
            max_fact_chunks=settings.max_fact_chunks,
            evidence_per_fact=settings.fact_evidence_shown,
        )

    def ask(question: str, verbose: bool = False) -> AnswerResult:
        return graphrag_answer(
            question,
            client=client,
            settings=settings,
            embed_question=lambda q: embed_query(
                client, q, settings.openai_embedding_model, settings.embedding_dim
            ),
            vector_retrieve=vector,
            graph_retrieve=graph.retrieve,
            generate=generate,
            verbose=verbose,
        )

    try:
        yield ask
    finally:
        driver.close()
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the GraphRAG pipeline a question.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--hops", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    with pipeline(get_settings(), args.top_k, args.hops) as ask:
        result = ask(args.question, verbose=args.verbose)

    print("\n" + result.answer)
    if result.citations_ok is False:
        print("\n[warning] some citations could not be verified and were removed")
    print(f"\nroute={result.route} latency={result.latency_ms}")


if __name__ == "__main__":
    main()
