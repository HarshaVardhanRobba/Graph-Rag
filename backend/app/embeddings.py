"""Shared embedding helper: entity resolution (1D), loading (1E) and queries (2B) use it."""

import math

from openai import OpenAI

BATCH_SIZE = 256  # well under the API's per-request input limit


def unit(vector: list[float]) -> list[float]:
    """Scale to length 1, so a dot product between two vectors is their cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else vector


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def embed_texts(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    """Embed texts in batches. Returns unit-length vectors in the same order as `texts`."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(unit(item.embedding) for item in ordered)
    return vectors
