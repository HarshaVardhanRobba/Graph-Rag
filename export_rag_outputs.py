"""Export (question, context, answer) rows from the Project 1 RAG to JSONL.

Run from the Project 1 repo:
    uv run python export_rag_outputs.py --questions questions.jsonl --out rag_outputs.jsonl
"""
import argparse
import atexit
import json
import sys
import time
from pathlib import Path

from backend.app.query.graphrag import AnswerResult
from backend.app.query.pipeline import QueryPipeline
from backend.app.settings import get_settings

_pipeline: QueryPipeline | None = None
_results: dict[str, AnswerResult] = {}


def _get_pipeline() -> QueryPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = QueryPipeline(get_settings())  # repo's own config and .env
        atexit.register(_pipeline.close)
    return _pipeline


def retrieve(question: str) -> list[str]:
    """Chunk texts placed in the answer prompt (AnswerResult.context_passages)."""
    result = _get_pipeline().answer(question)
    _results[question] = result
    return [p["text"] for p in result.context_passages]


def generate(question: str, chunks: list[str]) -> str:
    """The answer generated from those same chunks, in the call retrieve() made."""
    return _results.pop(question).answer


def load_done(out: Path) -> set[str]:
    """Questions already in the output file, so a re-run skips them."""
    if not out.exists():
        return set()
    with out.open(encoding="utf-8") as f:
        return {json.loads(line)["question"] for line in f if line.strip()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between calls")
    args = p.parse_args()

    lines = args.questions.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    done = load_done(args.out)
    errors_path = args.out.with_suffix(".errors.jsonl")
    ok = skipped = failed = 0
    total = len(questions)

    with args.out.open("a", encoding="utf-8") as out, errors_path.open("a", encoding="utf-8") as err:
        for i, q in enumerate(questions, 1):
            question = q["question"].strip()
            if question in done:
                skipped += 1
                continue
            try:
                chunks = retrieve(question)          # must return list[str]
                answer = generate(question, chunks)  # must return str
            except Exception as e:  # one bad question must not stop the loop
                err.write(json.dumps({"question": question, "error": repr(e)}, ensure_ascii=False) + "\n")
                err.flush()
                failed += 1
                print(f"[{i}/{total}] FAIL {e!r}", file=sys.stderr)
                continue

            row = {
                "question": question,
                "context": "\n\n---\n\n".join(chunks),
                "answer": answer,
                "bucket": q.get("bucket"),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()  # saved immediately, so a crash loses nothing
            done.add(question)
            ok += 1
            print(f"[{i}/{total}] ok")
            if args.sleep:
                time.sleep(args.sleep)

    print(f"Done: {ok} new, {skipped} skipped, {failed} failed (errors in {errors_path})")


if __name__ == "__main__":
    main()
