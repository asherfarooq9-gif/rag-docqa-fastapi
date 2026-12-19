"""LLM providers behind one interface: answer(question, passages) -> text with [chunk_id] cites.

ExtractiveLLM is the offline default: it quotes the most relevant sentences verbatim.
It cannot reason, paraphrase or combine facts - it is a deterministic stand-in so the
pipeline (retrieval, citations, IDK gate) can be tested without network access.
"""

import math
from typing import Protocol

from docqa.errors import ConfigError, ProviderError
from docqa.models import ScoredChunk
from docqa.prompting import SYSTEM_PROMPT, build_user_prompt
from docqa.text import split_sentences, terms


class LLM(Protocol):
    name: str

    def answer(self, question: str, passages: list[ScoredChunk]) -> str: ...


class ExtractiveLLM:
    name = "extractive-fake"

    def __init__(self, max_sentences: int = 3) -> None:
        self._max = max_sentences

    def answer(self, question: str, passages: list[ScoredChunk]) -> str:
        q = set(terms(question))
        sentences = [
            (rank, pos, sent, p.chunk.id, set(terms(sent)))
            for rank, p in enumerate(passages)
            for pos, sent in enumerate(split_sentences(p.chunk.text))
        ]
        # Rarer query terms (fewer sentences contain them) carry more weight.
        weight = {
            t: math.log(1 + len(sentences) / max(1, sum(t in s[4] for s in sentences))) for t in q
        }
        total = sum(weight.values()) or 1.0
        scored = [(sum(weight[t] for t in q & s[4]) / total, s) for s in sentences]
        scored = [x for x in scored if x[0] > 0]
        if not scored:
            return ""
        best = max(score for score, _ in scored)
        keep = sorted(
            (x for x in scored if x[0] >= 0.75 * best), key=lambda x: (-x[0], x[1][0], x[1][1])
        )[: self._max]
        keep.sort(key=lambda x: (x[1][0], x[1][1]))  # read in retrieval/document order
        return " ".join(f"{s[2]} [{s[3]}]" for _, s in keep)


class AnthropicLLM:
    """Claude via the Anthropic SDK. UNTESTED in CI (needs ANTHROPIC_API_KEY and network)."""

    def __init__(
        self, api_key: str | None, model: str, max_tokens: int = 600, timeout: float = 30.0
    ) -> None:
        if not api_key:
            raise ConfigError("ANTHROPIC_API_KEY is required for the anthropic LLM provider.")
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self._model = model
        self._max_tokens = max_tokens
        self.name = f"anthropic-{model}"

    def answer(self, question: str, passages: list[ScoredChunk]) -> str:
        import anthropic

        try:
            msg = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_user_prompt(question, passages)}],
            )
        except anthropic.APIError as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc
        return "".join(b.text for b in msg.content if b.type == "text").strip()


class OpenAILLM:
    """OpenAI chat completions. UNTESTED in CI (needs OPENAI_API_KEY and network)."""

    def __init__(
        self, api_key: str | None, model: str, max_tokens: int = 600, timeout: float = 30.0
    ) -> None:
        if not api_key:
            raise ConfigError("OPENAI_API_KEY is required for the openai LLM provider.")
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self._max_tokens = max_tokens
        self.name = f"openai-{model}"

    def answer(self, question: str, passages: list[ScoredChunk]) -> str:
        from openai import OpenAIError

        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                max_completion_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, passages)},
                ],
            )
        except OpenAIError as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc
        return (resp.choices[0].message.content or "").strip()
