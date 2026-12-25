from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AgentHub Memory Service"
    environment: str = "development"
    api_prefix: str = "/api/v1"

    jwt_secret: str = Field(default="change-me-in-development-only", repr=False)
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_issuer: str | None = None
    jwt_audience: str | None = None

    openai_api_key: str | None = Field(default=None, repr=False)
    mem0_llm_model: str = "gpt-5-mini"
    mem0_telemetry: bool = False
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 1536
    mem0_collection: str = "agenthub_memories"
    mem0_history_db_path: str = ".data/mem0/history.db"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "agenthub"
    postgres_user: str = "agenthub"
    postgres_password: str = Field(default="agenthub", repr=False)

    @model_validator(mode="after")
    def reject_default_production_secret(self):
        if self.environment.lower() in {"prod", "production"}:
            if self.jwt_secret == "change-me-in-development-only":
                raise ValueError("JWT_SECRET must be replaced in production")
            if len(self.jwt_secret) < 32:
                raise ValueError("JWT_SECRET must contain at least 32 characters in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
