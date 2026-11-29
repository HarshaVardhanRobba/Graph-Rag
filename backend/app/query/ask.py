"""Ask a question from the terminal, through the whole Part 2 pipeline.

Usage (from the project root, Docker running):
    uv run python -m backend.app.query.ask "Which methods improve on RAG?" -v
"""

import argparse
import logging

from backend.app.query.pipeline import QueryPipeline
from backend.app.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the GraphRAG pipeline a question.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--hops", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    pipeline = QueryPipeline(get_settings())
    try:
        result = pipeline.answer(
            args.question, top_k=args.top_k, hops=args.hops, verbose=args.verbose
        )
    finally:
        pipeline.close()

    print("\n" + result.answer)
    if result.citations_ok is False:
        print("\n[warning] some citations could not be verified and were removed")
    print(f"\nroute={result.route} latency={result.latency_ms}")


if __name__ == "__main__":
    main()
