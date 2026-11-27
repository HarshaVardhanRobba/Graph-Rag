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
    extract_model: str = "gpt-4o"
    answer_model: str = "gpt-4o-mini"

    # Pipeline knobs
    resolve_threshold: float = 0.90
    arxiv_query: str = "retrieval augmented generation"
    arxiv_max_results: int = 25

    # PostgreSQL: either a full URL, or the parts below to build one
    postgres_url: str | None = None
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "graph_rag"
    postgres_user: str = "postgres"
    postgres_password: str = "graph_rag_password"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "NEO4J_Graph_rag_PASSWORD"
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
