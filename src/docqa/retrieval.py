"""Hybrid retrieval: BM25 (exact terms, rare words, IDs) + vectors (soft matches),
fused with Reciprocal Rank Fusion.

Why RRF: BM25 scores and cosine similarities live on incomparable scales. RRF only
uses ranks (score = sum 1/(k+rank)), so there is nothing to calibrate and it is
robust when one retriever returns junk.
"""

import threading
from typing import Protocol

from rank_bm25 import BM25Plus

from docqa.embeddings import Embedder
from docqa.models import ChunkRecord, ScoredChunk
from docqa.stores.base import VectorStore
from docqa.text import terms

RRF_K = 60


class Reranker(Protocol):
    """Second-stage ordering of the fused candidates. A cross-encoder would plug in here."""

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]: ...


class NoopReranker:
    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        return candidates


class OverlapReranker:
    """Cheap lexical rerank: fused score plus a bonus for query-term coverage.
    A stand-in for a learned cross-encoder, not a replacement for one."""

    def __init__(self, weight: float = 0.02) -> None:
        self._weight = weight

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        q = set(terms(query))
        if not q:
            return candidates

        def key(c: ScoredChunk) -> float:
            coverage = len(q & set(terms(c.chunk.text))) / len(q)
            return c.score + self._weight * coverage

        return sorted(candidates, key=key, reverse=True)


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidate_k: int = 20,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._reranker = reranker or NoopReranker()
        self._candidate_k = candidate_k
        self._lock = threading.Lock()
        self._bm25_rev = -1
        self._bm25: BM25Plus | None = None
        self._chunks: list[ChunkRecord] = []

    def _ensure_bm25(self) -> tuple[BM25Plus | None, list[ChunkRecord]]:
        """Return an index and the chunk list it was built from, as one consistent snapshot
        (requests run in a threadpool; a concurrent rebuild must not swap one under us).
        Rebuilt lazily whenever the store revision changes (upload/delete)."""
        with self._lock:
            rev = self._store.revision()
            if rev == self._bm25_rev:
                return self._bm25, self._chunks
            self._chunks = self._store.all_chunks()
            corpus = [terms(c.text) for c in self._chunks]
            # BM25Plus, not Okapi: Okapi's IDF goes <= 0 for terms in half the corpus, so
            # tiny corpora (one or two documents) scored nothing at all.
            self._bm25 = BM25Plus(corpus) if any(corpus) else None
            self._bm25_rev = rev
            return self._bm25, self._chunks

    def _bm25_ranking(self, query: str) -> list[tuple[ChunkRecord, float]]:
        bm25, chunks = self._ensure_bm25()
        q_terms = terms(query)
        if bm25 is None or not q_terms:
            return []
        scores = bm25.get_scores(q_terms)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(chunks[i], float(scores[i])) for i in order[: self._candidate_k]
                if scores[i] > 0]  # fmt: skip

    def retrieve(self, query: str, top_k: int) -> list[ScoredChunk]:
        qvec = self._embedder.embed([query])[0]
        vec_hits = self._store.vector_search(qvec, self._candidate_k)
        bm_hits = self._bm25_ranking(query)

        by_id = {c.id: c for c, _ in vec_hits} | {c.id: c for c, _ in bm_hits}
        vec_score = {c.id: s for c, s in vec_hits}
        bm_score = {c.id: s for c, s in bm_hits}
        fused = reciprocal_rank_fusion([[c.id for c, _ in vec_hits], [c.id for c, _ in bm_hits]])
        candidates = [
            ScoredChunk(by_id[cid], score, vec_score.get(cid), bm_score.get(cid))
            for cid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        ]
        return self._reranker.rerank(query, candidates)[:top_k]
