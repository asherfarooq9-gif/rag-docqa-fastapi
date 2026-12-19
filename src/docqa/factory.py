"""Wire concrete providers from Settings. Kept separate so tests can inject fakes directly."""

from docqa.config import Settings
from docqa.embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from docqa.errors import ConfigError
from docqa.llm import LLM, AnthropicLLM, ExtractiveLLM, OpenAILLM
from docqa.stores.base import VectorStore


def _secret(value: object) -> str | None:
    return value.get_secret_value() if hasattr(value, "get_secret_value") else None


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "openai":
        return OpenAIEmbedder(
            _secret(s.openai_api_key), s.openai_embedding_model, s.openai_embedding_dim,
            s.llm_timeout_s,
        )  # fmt: skip
    return HashingEmbedder(s.hashing_dim)


def build_llm(s: Settings) -> LLM:
    if s.llm_provider == "anthropic":
        return AnthropicLLM(
            _secret(s.anthropic_api_key), s.anthropic_model, s.llm_max_tokens, s.llm_timeout_s
        )
    if s.llm_provider == "openai":
        return OpenAILLM(
            _secret(s.openai_api_key), s.openai_model, s.llm_max_tokens, s.llm_timeout_s
        )
    return ExtractiveLLM()


def build_store(s: Settings, dim: int) -> VectorStore:
    if s.store == "pgvector":
        from docqa.stores.pgvector_store import PgVectorStore

        if not s.database_url:
            raise ConfigError("DOCQA_DATABASE_URL is required when DOCQA_STORE=pgvector.")

        return PgVectorStore(s.database_url, dim)
    from pathlib import Path

    from docqa.stores.sqlite_store import SQLiteStore

    if s.sqlite_path != ":memory:":
        Path(s.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    return SQLiteStore(s.sqlite_path)
