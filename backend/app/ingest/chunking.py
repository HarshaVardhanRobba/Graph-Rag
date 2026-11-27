"""Split papers into chunks with ids like "2401.12345:0"."""

import json
import re
from pathlib import Path

CHUNKS_PATH = Path("data/chunks.jsonl")
MAX_CHARS = 1000       # most abstracts -> 1-2 chunks
OVERLAP_CHARS = 150    # roughly one sentence carried into the next chunk
MAX_HEADER_AUTHORS = 10

# Split after . ! or ? when followed by whitespace and an uppercase letter or digit.
# "e.g. the" is not split (lowercase follows); "et al. The" is, which is acceptable.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    """Fallback for one sentence longer than max_chars: cut on word boundaries."""
    pieces, current = [], ""
    for word in sentence.split():
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_text(
    text: str, max_chars: int = MAX_CHARS, overlap_chars: int = OVERLAP_CHARS
) -> list[str]:
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")

    sentences: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) > max_chars:
            sentences.extend(_hard_split(sentence, max_chars))
        else:
            sentences.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*current, sentence])
        if current and len(candidate) > max_chars:
            chunks.append(" ".join(current))
            # Carry trailing sentences that fit inside the overlap budget.
            overlap: list[str] = []
            for previous in reversed(current):
                if len(" ".join([previous, *overlap])) > overlap_chars:
                    break
                overlap.insert(0, previous)
            current = [*overlap, sentence]
        else:
            current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def make_header(paper: dict) -> str:
    authors = paper["authors"][:MAX_HEADER_AUTHORS]
    author_text = ", ".join(authors)
    if len(paper["authors"]) > MAX_HEADER_AUTHORS:
        author_text += ", et al."
    return f"Title: {paper['title']}\nAuthors: {author_text}\nDate: {paper['date']}\n\n"


def chunk_paper(paper: dict) -> list[dict]:
    pieces = split_text(paper["abstract"]) or [""]
    return [
        {
            "chunk_id": f"{paper['id']}:{i}",
            "doc_id": paper["id"],
            "text": (make_header(paper) + piece if i == 0 else piece).strip(),
        }
        for i, piece in enumerate(pieces)
    ]


def save_chunks(chunks: list[dict], path: Path = CHUNKS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for chunk in chunks:
            out.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]