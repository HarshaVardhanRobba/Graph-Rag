"""3A.2: request and response models. Out-of-range values get a 422 automatically."""

from typing import Literal

from pydantic import BaseModel, Field

PREVIEW_CHARS = 300  # passage text in responses is cut to this; the model saw it all


class QuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    hops: int = Field(2, ge=1, le=3)
    verbose: bool = False  # 3A.4.3: prints to the server log, not returned


class FactOut(BaseModel):
    src: str
    src_label: str
    rel: str
    dst: str
    dst_label: str
    chunks: list[str]  # up to 3 evidence ids


class PassageOut(BaseModel):
    chunk_id: str
    doc_id: str
    text: str  # first PREVIEW_CHARS characters
    score: float | None  # None for passages pulled in as graph-fact evidence
    source: Literal["vector", "graph"]


class QuestionResponse(BaseModel):
    answer: str
    route: str
    confidence: float
    route_overridden: bool
    template: str | None  # graph template used, or fallback_neighborhood
    fallback_reason: str | None
    citations: list[str]
    citations_ok: bool | None  # None when no answer was generated (chitchat, nothing found)
    repaired: bool
    redirected: bool  # the papers didn't cover it; the answer redirects to one they do
    facts: list[FactOut]
    passages: list[PassageOut]  # every passage the model saw, vector hits first
    latency_ms: dict[str, int]


class IngestRequest(BaseModel):
    query: str = Field(min_length=2, max_length=300)  # an arXiv search query
    max_papers: int = Field(5, ge=1, le=25)
    max_chunks: int | None = Field(None, ge=1, le=100)  # caps extraction spend


JobStatus = Literal["queued", "fetching", "ingesting", "done", "failed"]


class IngestJob(BaseModel):
    job_id: str
    status: JobStatus
    query: str
    log: list[str] = []
    result: dict | None = None
    error: str | None = None
