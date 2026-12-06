"""Read-only validation of an export_rag_outputs.py JSONL file.

Usage (from the project root):
    uv run python scripts/validate_export.py rag_outputs_v3.jsonl
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def is_empty(value) -> bool:
    return not isinstance(value, str) or not value.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an exported RAG outputs JSONL file.")
    parser.add_argument("path", type=Path, help="JSONL file written by export_rag_outputs.py")
    args = parser.parse_args()

    rows: list[tuple[int, dict]] = []
    bad: list[tuple[int, str]] = []
    lines = args.path.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append((n, json.loads(line)))
        except json.JSONDecodeError as e:
            bad.append((n, str(e)))

    print(f"file: {args.path}")
    print(f"total non-blank lines: {len(rows) + len(bad)}   JSON parse failures: {len(bad)} {bad}")
    if not rows:
        return
    print(f"empty/whitespace context: {[n for n, r in rows if is_empty(r.get('context'))]}")
    print(f"empty/whitespace answer:  {[n for n, r in rows if is_empty(r.get('answer'))]}")
    no_facts = [n for n, r in rows if "GRAPH FACTS:" not in (r.get("context") or "")]
    print(f"no graph facts in context (lines): {no_facts}  ({len(no_facts)}/{len(rows)})")
    print(f"per bucket: {dict(Counter(r.get('bucket') for _, r in rows))}")
    print(f"per route: {dict(Counter(r.get('route', '<missing>') for _, r in rows))}")
    repaired = [n for n, r in rows if r.get("repaired") is True]
    missing = sum("repaired" not in r for _, r in rows)
    print(
        f"repaired (citation-repair call ran): {len(repaired)}/{len(rows)} lines {repaired}"
        + (f"   field missing on {missing} lines" if missing else "")
    )
    counts = Counter(r.get("question") for _, r in rows)
    dups = {q: c for q, c in counts.items() if c > 1}
    print(f"duplicate questions: {dups or 'none'}")
    for key in ("context", "answer"):
        lens = [len(r.get(key) or "") for _, r in rows]
        print(
            f"{key} length chars: min={min(lens)} "
            f"median={statistics.median(lens)} max={max(lens)}"
        )


if __name__ == "__main__":
    main()
