from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AgentHub Memory Service"
    environment: str = "development"
    api_prefix: str = "/api/v1"
    jwt_secret: str = Field(default="change-me-in-development-only", repr=False)
    jwt_algorithm: str = "HS256"

    mem0_provider: str = "pgvector"
    mem0_collection: str = "agenthub_memories"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "agenthub"
    postgres_user: str = "agenthub"
    postgres_password: str = Field(default="agenthub", repr=False)
    openai_api_key: str | None = Field(default=None, repr=False)
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 1536


@lru_cache
def get_settings() -> Settings:
    return Settings()
