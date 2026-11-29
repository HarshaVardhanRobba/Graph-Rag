"""Shared embedding helper: entity resolution (1D), loading (1E) and queries (2B) use it."""

import math

from openai import OpenAI

BATCH_SIZE = 256  # well under the API's per-request input limit


def unit(vector: list[float]) -> list[float]:
    """Scale to length 1, so a dot product between two vectors is their cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else vector


def vector_literal(vector: list[float]) -> str:
    """pgvector accepts '[0.1,0.2,...]' cast to vector; no driver adapter needed."""
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def embed_query(
    client: OpenAI, text: str, model: str, dimensions: int | None = None
) -> list[float]:
    """2B.1: embed one question, raw text with no prefix. Same model and dimensions as
    ingestion, or the vectors are not comparable."""
    return embed_texts(client, [text], model, dimensions)[0]


def embed_texts(
    client: OpenAI, texts: list[str], model: str, dimensions: int | None = None
) -> list[list[float]]:
    """Embed texts in batches. Returns unit-length vectors in the same order as `texts`.

    `dimensions` asks text-embedding-3 models for shorter vectors (text-embedding-3-large
    returns 3072 by default); it must match the vector(N) columns in Postgres.
    """
    optional = {} if dimensions is None else {"dimensions": dimensions}
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch, **optional)
        ordered = sorted(response.data, key=lambda item: item.index)
        for item in ordered:
            if dimensions is not None and len(item.embedding) != dimensions:
                raise ValueError(
                    f"{model} returned {len(item.embedding)} dimensions, expected {dimensions}"
                )
            vectors.append(unit(item.embedding))
    return vectors
