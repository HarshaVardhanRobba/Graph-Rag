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

from backend.app.query.answer import GeneratedAnswer
from backend.app.query.pipeline import QueryPipeline
from backend.app.settings import get_settings

_pipeline: QueryPipeline | None = None
_answers: dict[str, str] = {}
_last_context: list[str] = []  # Context.text of the latest answer call
_last_repaired: list[bool] = []  # GeneratedAnswer.repaired of the latest answer call
# Extra row fields per question, from the same pipeline call as its context and answer
_extras: dict[str, dict] = {}


def _get_pipeline() -> QueryPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = QueryPipeline(get_settings())  # repo's own config and .env
        atexit.register(_pipeline.close)
        real_generate = _pipeline._generate

        def recording_generate(question, facts, passages) -> GeneratedAnswer:
            # Same call as before; also keep the exact context text the answer LLM saw
            # ("GRAPH FACTS:" block, then "PASSAGES:" with [chunk_id] labels) and whether
            # the citation-repair second call ran.
            generated = real_generate(question, facts, passages)
            if generated.context is not None:
                _last_context.append(generated.context.text)
            _last_repaired.append(generated.repaired)
            return generated

        _pipeline._generate = recording_generate  # instance only; Project 1 code unchanged
    return _pipeline


def retrieve(question: str) -> list[str]:
    """The exact context text given to the answer LLM, as one element. Empty when no
    answer call ran (chitchat, or retrieval found nothing)."""
    _last_context.clear()
    _last_repaired.clear()
    result = _get_pipeline().answer(question)
    _answers[question] = result.answer
    # The router's decision for this call: vector, graph or both; chitchat means no
    # retrieval ran, saved as "none". Not available inside _generate, so read it here.
    _extras[question] = {
        "route": "none" if result.route == "chitchat" else result.route,
        "repaired": any(_last_repaired),  # False when no answer call ran
    }
    return list(_last_context)


def generate(question: str, chunks: list[str]) -> str:
    """The answer generated from that same context, in the call retrieve() made."""
    return _answers.pop(question)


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
                **_extras.pop(question),  # route, repaired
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
