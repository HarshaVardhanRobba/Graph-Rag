"""Fetch arXiv papers, save them, and chunk them.

Usage (from the project root):
    uv run python -m backend.app.ingest.fetch_arxiv --max 25
    uv run python -m backend.app.ingest.fetch_arxiv --query 'abs:"rag"' --max 25
"""

import argparse
import json
import re
from pathlib import Path

import arxiv

from backend.app.ingest.chunking import CHUNKS_PATH, chunk_paper, save_chunks
from backend.app.settings import get_settings

PAPERS_PATH = Path("data/papers.jsonl")
_VERSION_SUFFIX = re.compile(r"v\d+$")


def paper_id(raw_id: str) -> str:
    """Normalise any arXiv id form to a stable, URL- and chunk-id-safe id.

    "http://arxiv.org/abs/2401.12345v2" -> "2401.12345"
    "2401.12345v2"                      -> "2401.12345"
    "cs/0112017v1"                      -> "cs_0112017"
    """
    short = raw_id.rsplit("/abs/", 1)[-1]  # drop the URL prefix if present
    short = _VERSION_SUFFIX.sub("", short)  # drop the version: same paper, any version
    return short.replace("/", "_")  # old-style ids contain a slash


def clean_text(text: str) -> str:
    return " ".join(text.split())


def result_to_paper(result: arxiv.Result) -> dict:
    return {
        "id": paper_id(result.entry_id),
        "title": clean_text(result.title),
        "authors": [author.name for author in result.authors],
        "abstract": clean_text(result.summary),
        "date": result.published.date().isoformat(),
        "category": result.primary_category,  # e.g. "cs.CL"; used by the Paper node (1E)
    }


def fetch_papers(query: str, max_results: int) -> list[dict]:
    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers: dict[str, dict] = {}
    for result in client.results(search):
        paper = result_to_paper(result)
        papers.setdefault(paper["id"], paper)  # first occurrence wins
    return list(papers.values())


def save_papers(papers: list[dict], path: Path = PAPERS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for paper in papers:
            out.write(json.dumps(paper, ensure_ascii=False) + "\n")


def load_papers(path: Path = PAPERS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Fetch arXiv papers and chunk them.")
    parser.add_argument("--query", default=settings.arxiv_query)
    parser.add_argument("--max", dest="max_results", type=int, default=settings.arxiv_max_results)
    args = parser.parse_args()

    print(f"query={args.query!r} max={args.max_results}")
    papers = fetch_papers(args.query, args.max_results)
    save_papers(papers)

    chunks = [chunk for paper in papers for chunk in chunk_paper(paper)]
    save_chunks(chunks)

    print(f"saved {len(papers)} papers to {PAPERS_PATH}")
    print(f"saved {len(chunks)} chunks to {CHUNKS_PATH}")
    if len(papers) < args.max_results:
        print(
            f"note: arXiv returned fewer papers than requested ({len(papers)}/{args.max_results})"
        )


if __name__ == "__main__":
    main()
