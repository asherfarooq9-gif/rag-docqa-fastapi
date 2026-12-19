"""Real-provider classes cannot be exercised offline; test construction guards and
request shaping with stub clients."""

from types import SimpleNamespace

import pytest

from docqa.config import Settings
from docqa.embeddings import OpenAIEmbedder
from docqa.errors import ConfigError
from docqa.factory import build_embedder, build_llm
from docqa.llm import AnthropicLLM, ExtractiveLLM, OpenAILLM
from docqa.models import ChunkRecord, ScoredChunk


def _passage(text: str) -> ScoredChunk:
    return ScoredChunk(
        ChunkRecord("aaaaaaaaaaaa:0", "aaaaaaaaaaaa", 0, text, 1, None, "f.txt"), 1.0
    )


def test_missing_keys_fail_fast() -> None:
    with pytest.raises(ConfigError):
        AnthropicLLM(None, "m")
    with pytest.raises(ConfigError):
        OpenAILLM(None, "m")
    with pytest.raises(ConfigError):
        OpenAIEmbedder(None, "m", 8)


def test_factory_selects_providers() -> None:
    s = Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="sk-test")  # type: ignore[call-arg]
    assert build_llm(s).name == "anthropic-claude-sonnet-5-5"
    s2 = Settings(_env_file=None, embedding_provider="openai", openai_api_key="sk-test")  # type: ignore[call-arg]
    assert build_embedder(s2).name.startswith("openai-")


def test_anthropic_request_shape_and_parsing() -> None:
    llm = AnthropicLLM("sk-test", "claude-sonnet-5-5")
    seen: dict[str, object] = {}

    def create(**kw: object) -> SimpleNamespace:
        seen.update(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Yes [aaaaaaaaaaaa:0]")])

    llm._client = SimpleNamespace(messages=SimpleNamespace(create=create))  # type: ignore[assignment]
    out = llm.answer("q?", [_passage("Some text.")])
    assert out == "Yes [aaaaaaaaaaaa:0]"
    assert "untrusted" in str(seen["system"]).lower()
    assert "<document" in str(seen["messages"])


def test_openai_embedder_batches_and_normalises() -> None:
    emb = OpenAIEmbedder("sk-test", "m", 3)
    calls: list[int] = []

    def create(model: str, input: list[str]) -> SimpleNamespace:
        calls.append(len(input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0, 0.0]) for _ in input])

    emb._client = SimpleNamespace(embeddings=SimpleNamespace(create=create))  # type: ignore[assignment]
    out = emb.embed(["t"] * 100)
    assert calls == [96, 4]
    assert abs(float(out[0][0]) - 0.6) < 1e-6


def test_openai_embedder_dim_mismatch() -> None:
    emb = OpenAIEmbedder("sk-test", "m", 5)
    emb._client = SimpleNamespace(  # type: ignore[assignment]
        embeddings=SimpleNamespace(
            create=lambda model, input: SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 2.0]) for _ in input]
            )
        )
    )
    with pytest.raises(ConfigError):
        emb.embed(["x"])


def test_extractive_llm_quotes_with_citation() -> None:
    out = ExtractiveLLM().answer(
        "queen eggs", [_passage("The queen lays eggs daily. Drones do nothing.")]
    )
    assert out == "The queen lays eggs daily. [aaaaaaaaaaaa:0]"
