"""Configuration via environment (prefix DOCQA_); provider API keys use the
vendors' standard variable names so existing tooling just works."""

import ipaddress
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from docqa.errors import ConfigError

MIN_API_KEY_LENGTH = 16


def is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False  # a hostname or wildcard: assume it is reachable from elsewhere


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_", env_file=".env", extra="ignore")

    embedding_provider: Literal["hashing", "openai"] = "hashing"
    llm_provider: Literal["extractive", "anthropic", "openai"] = "extractive"
    store: Literal["sqlite", "pgvector"] = "sqlite"

    sqlite_path: str = "data/docqa.sqlite3"
    database_url: str | None = None  # required for the pgvector store; no default credentials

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
    max_pdf_chars: int = Field(default=2_000_000, ge=1000)  # extracted text cap
    pdf_timeout_s: float = Field(default=30.0, gt=0)
    pdf_memory_mb: int = Field(default=1024, ge=128)
    pdf_max_concurrency: int = Field(default=4, ge=1)
    max_json_body_bytes: int = Field(default=64 * 1024, ge=1024)  # every non-upload route
    max_chunks_per_doc: int = Field(default=2000, ge=1)
    max_total_chunks: int = Field(default=50_000, ge=1)
    max_embed_chars_per_request: int = Field(default=2_000_000, ge=1)  # embedding spend per upload
    chunk_tokens: int = Field(default=180, ge=20)
    chunk_overlap: int = Field(default=30, ge=0)
    top_k: int = Field(default=4, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=200)
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    log_level: str = "INFO"

    # Access control. The bind host is declared here (the container sets it to 0.0.0.0) so
    # the app can refuse to start exposed without a key; `python -m docqa` binds to it too.
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_key: SecretStr | None = None
    auth_disabled: bool = False
    rate_limit_per_minute: float = Field(default=120.0, ge=0.0)  # 0 turns the limiter off
    rate_limit_burst: int = Field(default=30, ge=1)

    @model_validator(mode="after")
    def _overlap_below_chunk_size(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("DOCQA_CHUNK_OVERLAP must be smaller than DOCQA_CHUNK_TOKENS")
        return self

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def auth_enforced(self) -> bool:
        return self.api_key is not None

    def check_exposure(self) -> None:
        """Fail loudly at startup instead of serving an open, token-spending API."""
        if self.api_key is not None:
            if self.auth_disabled:
                raise ConfigError("DOCQA_API_KEY and DOCQA_AUTH_DISABLED=true are contradictory.")
            if len(self.api_key.get_secret_value()) < MIN_API_KEY_LENGTH:
                raise ConfigError(
                    f"DOCQA_API_KEY must be at least {MIN_API_KEY_LENGTH} characters."
                )
        elif not self.auth_disabled and not is_loopback_host(self.host):
            raise ConfigError(
                f"Refusing to start: bound to non-loopback host '{self.host}' with no "
                "DOCQA_API_KEY. Set DOCQA_API_KEY, or set DOCQA_AUTH_DISABLED=true to "
                "serve without authentication on purpose."
            )
