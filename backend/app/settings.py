from functools import lru_cache
from urllib.parse import quote

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env.

    Empty values in .env are ignored, so a blank line like ``POSTGRES_URL=``
    falls back to the default or derived value instead of an empty string.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    app_name: str = "graph-rag"
    log_level: str = "INFO"

    # LLM gateway: every chat call goes through it, and the gateway picks the model.
    # Callers name a request class instead: "fast", "smart" or "bulk".
    gateway_url: str = "http://localhost:8000/v1"
    gateway_key: str | None = None  # this project's key (tenant "graph-rag")
    gateway_timeout_s: float = 60.0
    gateway_job_poll_s: float = 2.0
    gateway_job_timeout_s: float = 1800.0
    gateway_max_in_flight: int = 20  # ingestion jobs submitted at once

    # OpenAI: embeddings ONLY (the gateway handles chat, not embeddings).
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # Routing (Part 2A): below router_min_confidence the route becomes "both"
    router_min_confidence: float = 0.6
    router_max_tokens: int = 100
    chitchat_max_tokens: int = 200

    # Vector retrieval (Part 2B)
    vector_top_k: int = 5  # default passages per question; the API may pass its own
    max_top_k: int = 50  # hard upper bound on any requested top_k
    pg_ef_search: int = 100  # HNSW candidates inspected per query; kept >= top_k
    vector_min_score: float | None = None  # optional cosine cutoff; unset = always top_k

    # Graph retrieval (Part 2C)
    planner_max_tokens: int = 300
    graph_hops: int = 2  # default hops; always clamped to 1-3
    # 2C.2.3. 0.9, not the spec's 0.6: measured, 'Self-RAG' (not in the graph) linked to
    # RAG at 0.88. Exact names and 1D aliases are tried first, so this only gates guesses.
    entity_link_min_score: float = 0.90
    # 2C.5.3: question-to-entity similarity runs lower than name-to-name, so the fallback
    # keeps its own cutoff (the spec's 0.8 x 0.6).
    fallback_min_score: float = 0.48
    path_limit: int = 200  # 2C.4.2: paths examined per query
    fact_limit: int = 60  # 2C.4.2: facts returned to the model

    # API (Part 3A)
    # 3A.6.3: when set, every endpoint except /health requires the header X-API-Key.
    api_key: str | None = None
    cors_origins: list[str] = ["http://localhost:8501"]  # 3A.6.2
    # 3A.4.2: raw exception text in 500 responses. Off: the caller gets a reference id and
    # the details go to the server log.
    api_expose_errors: bool = False

    # Context and answer (Parts 2D, 2E)
    # 2D.2: extra passages fetched for graph-fact evidence. 10, not 6: at 6 a fact's real
    # evidence was cut and the model cited a neighbouring chunk for it instead.
    max_fact_chunks: int = 10
    fact_evidence_shown: int = 3  # 2D.1: evidence ids considered per fact
    answer_max_tokens: int = 900
    answer_temperature: float | None = 0.0  # None for models that reject temperature

    # Extraction (Part 1C)
    min_extract_conf: float = 0.5
    extract_max_tokens: int = 1500
    extract_price_in_per_mtok: float | None = None
    extract_price_out_per_mtok: float | None = None

    # Escalation: hard chunks are re-extracted with a stronger request class
    # (unset = no escalation; "smart" = the gateway's stronger models).
    extract_fallback_class: str | None = None
    extract_fallback_max_tokens: int = 4000
    escalate_drop_ratio: float = 0.5

    # Entity resolution (Part 1D)
    # similarity >= resolve_threshold: merge; resolve_grey_low <= similarity < threshold: ask
    # the judge, a gateway call with this request class (unset = never merge in the grey
    # zone); below resolve_grey_low: separate.
    resolve_judge_class: str | None = None
    resolve_grey_low: float = 0.80
    resolve_max_tokens: int = 2000
    # 0.95, not the spec's 0.90: on the first corpus every 0.90-0.92 auto-merge was wrong
    # ("unsupervised fine-tuning" -> "supervised fine-tuning"). Those pairs now go to the judge.
    resolve_threshold: float = 0.95

    # Pipeline knobs
    arxiv_query: str = "retrieval augmented generation"
    arxiv_max_results: int = 25

    # PostgreSQL: either a full URL, or the parts below to build one
    postgres_url: str | None = None
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 ::1 first and hangs,
    # because Docker publishes the ports on IPv4 only.
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "graph_rag"
    postgres_user: str = "postgres"
    postgres_password: str = ""

    # Neo4j
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    @model_validator(mode="after")
    def _build_postgres_url(self) -> "Settings":
        if not self.postgres_url:
            self.postgres_url = (
                f"postgresql+psycopg://{quote(self.postgres_user, safe='')}"
                f":{quote(self.postgres_password, safe='')}"
                f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
