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

    # LLM providers
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # OpenAI models (router / extractor use GPT-4o-mini, answers use GPT-4o-mini)
    router_model: str = "gpt-4o-mini"
    extract_model: str = "gpt-4o-mini"
    answer_model: str = "gpt-4o-mini"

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
    planner_model: str | None = None  # unset = router_model
    planner_max_tokens: int = 300
    graph_hops: int = 2  # default hops; always clamped to 1-3
    entity_link_min_score: float = 0.6  # 2C.2.3; the fallback uses 0.8 x this
    path_limit: int = 200  # 2C.4.2: paths examined per query
    fact_limit: int = 60  # 2C.4.2: facts returned to the model

    # Extraction (Part 1C)
    min_extract_conf: float = 0.5
    extract_max_tokens: int = 1500
    extract_price_in_per_mtok: float | None = None
    extract_price_out_per_mtok: float | None = None

    # Escalation: hard chunks go to a stronger model (unset = no escalation)
    extract_fallback_model: str | None = None
    extract_fallback_max_tokens: int = 4000
    escalate_drop_ratio: float = 0.5

    # Entity resolution (Part 1D)
    # similarity >= resolve_threshold: merge; resolve_grey_low <= similarity < threshold: ask
    # resolve_model (unset = never merge in the grey zone); below resolve_grey_low: separate.
    resolve_model: str | None = None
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
