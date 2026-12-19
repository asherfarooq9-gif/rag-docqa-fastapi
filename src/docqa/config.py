"""Configuration via environment (prefix DOCQA_); provider API keys use the
vendors' standard variable names so existing tooling just works."""

from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_", env_file=".env", extra="ignore")

    embedding_provider: Literal["hashing", "openai"] = "hashing"
    llm_provider: Literal["extractive", "anthropic", "openai"] = "extractive"
    store: Literal["sqlite", "pgvector"] = "sqlite"

    sqlite_path: str = "data/docqa.sqlite3"
    database_url: str = "postgresql://docqa:docqa@localhost:5432/docqa"

    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "DOCQA_OPENAI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "DOCQA_ANTHROPIC_API_KEY"),
    )
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dim: int = 1536
    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 600
    llm_timeout_s: float = 30.0

    hashing_dim: int = 1024

    max_upload_bytes: int = 10 * 1024 * 1024
    max_pdf_pages: int = 300
    chunk_tokens: int = Field(default=180, ge=20)
    chunk_overlap: int = Field(default=30, ge=0)
    top_k: int = Field(default=4, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=200)
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _overlap_below_chunk_size(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("DOCQA_CHUNK_OVERLAP must be smaller than DOCQA_CHUNK_TOKENS")
        return self
