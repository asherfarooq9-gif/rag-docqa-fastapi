import numpy as np

from docqa.embeddings import HashingEmbedder
from docqa.models import ChunkRecord, ScoredChunk
from docqa.retrieval import HybridRetriever, OverlapReranker, reciprocal_rank_fusion
from docqa.stores.sqlite_store import SQLiteStore
from tests.test_store import add


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(256)
    a, b = e.embed(["river delta silt"]), e.embed(["river delta silt"])
    assert np.array_equal(a, b)
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5


def test_hashing_embedder_ranks_overlap_higher() -> None:
    e = HashingEmbedder(1024)
    q, near, far = e.embed(["bee hive honey", "honey from the bee hive", "ocean tide waves"])
    assert float(q @ near) > float(q @ far)


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert fused["a"] == fused["b"] > fused["c"]
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_single_list_keeps_order() -> None:
    fused = reciprocal_rank_fusion([["x", "y"], []])
    assert fused["x"] > fused["y"]


def test_hybrid_finds_exact_rare_token(mem_store: SQLiteStore) -> None:
    # Needs >2 chunks: BM25Okapi's idf is 0 for a term present in half of a 2-chunk corpus.
    store, emb = mem_store, HashingEmbedder(512)
    add(
        store,
        emb,
        "d1",
        [
            "The error code is ZX9941 for the pump.",
            "Bees make honey in summer.",
            "Rivers carry silt to the sea.",
            "Lamps burn oil at night.",
        ],
    )
    r = HybridRetriever(store, emb)
    hits = r.retrieve("ZX9941", 1)
    assert "ZX9941" in hits[0].chunk.text
    assert hits[0].bm25_score is not None


def test_bm25_rebuilds_after_mutation(mem_store: SQLiteStore) -> None:
    store, emb = mem_store, HashingEmbedder(512)
    r = HybridRetriever(store, emb)
    assert r.retrieve("anything", 3) == []
    add(store, emb, "d1", ["Granite is a hard rock.", "Sand is soft.", "Clay is sticky."])
    assert r.retrieve("granite", 3)
    store.delete_document("d1")
    assert r.retrieve("granite", 3) == []


def test_overlap_reranker_promotes_coverage() -> None:
    def sc(i: str, text: str, score: float) -> ScoredChunk:
        return ScoredChunk(ChunkRecord(i, "d", 0, text, None, None, "f"), score)

    ranked = OverlapReranker(weight=1.0).rerank(
        "red apple pie", [sc("a", "green grass", 0.03), sc("b", "red apple pie recipe", 0.02)]
    )
    assert ranked[0].chunk.id == "b"
