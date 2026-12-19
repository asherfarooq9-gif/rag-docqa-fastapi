"""Embedding providers behind one tiny interface.

HashingEmbedder is an OFFLINE, deterministic stand-in: signed feature hashing of
stemmed words and word bigrams. It captures lexical overlap only - it has no
notion of synonyms or meaning, so it is strictly weaker than a trained embedding
model. It exists so tests and the demo run anywhere with reproducible results.
"""

import hashlib
import itertools
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from docqa.errors import ConfigError, ProviderError
from docqa.text import terms

Vectors = NDArray[np.float32]


# Bump when a change makes the same text embed differently (tokeniser, hashing scheme, ...),
# so stores built earlier are refused instead of silently returning poor matches.
#   1: ASCII-only tokenisation   2: Unicode-letter tokenisation (e1ef4fc)
HASHING_VERSION = "2"
OPENAI_EMBEDDER_VERSION = "1"


class Embedder(Protocol):
    name: str
    dim: int
    version: str  # compatibility stamp for stored vectors; see HASHING_VERSION

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Return an (n, dim) float32 matrix of L2-normalised row vectors."""
        ...


def _normalise(matrix: Vectors) -> Vectors:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"
        self.version = HASHING_VERSION

    def _bucket(self, feature: str) -> tuple[int, float]:
        # blake2b, not hash(): Python's str hash is salted per process.
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def embed(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = terms(text)
            features = words + [f"{a}_{b}" for a, b in itertools.pairwise(words)]
            for feature in features:
                idx, sign = self._bucket(feature)
                out[row, idx] += sign
            # sublinear scaling dampens very frequent terms
            out[row] = np.sign(out[row]) * np.log1p(np.abs(out[row]))
        return _normalise(out)


class OpenAIEmbedder:
    """Real embeddings via the OpenAI SDK. UNTESTED in CI (needs OPENAI_API_KEY and network)."""

    BATCH = 96

    def __init__(self, api_key: str | None, model: str, dim: int, timeout: float = 30.0) -> None:
        if not api_key:
            raise ConfigError("OPENAI_API_KEY is required for the openai embedding provider.")
        from openai import OpenAI  # lazy: keep the offline path import-light

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self.dim = dim
        self.name = f"openai-{model}-{dim}"
        self.version = OPENAI_EMBEDDER_VERSION

    def embed(self, texts: Sequence[str]) -> Vectors:
        from openai import OpenAIError

        rows: list[list[float]] = []
        try:
            for start in range(0, len(texts), self.BATCH):
                batch = list(texts[start : start + self.BATCH])
                resp = self._client.embeddings.create(model=self._model, input=batch)
                rows.extend(item.embedding for item in resp.data)
        except OpenAIError as exc:
            raise ProviderError(f"OpenAI embeddings failed: {exc}") from exc
        matrix = np.asarray(rows, dtype=np.float32).reshape(len(texts), -1)
        if matrix.shape[1] != self.dim:
            raise ConfigError(
                f"Embedding dim {matrix.shape[1]} != DOCQA_OPENAI_EMBEDDING_DIM={self.dim}."
            )
        return _normalise(matrix)
