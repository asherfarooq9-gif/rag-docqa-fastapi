import numpy as np
import pytest

from docqa.embeddings import Embedder, HashingEmbedder
from docqa.errors import ConfigError
from docqa.models import ChunkRecord, DocumentRecord
from docqa.stores.base import VectorStore
from docqa.stores.sqlite_store import SQLiteStore


def add(store: VectorStore, emb: Embedder, doc_id: str, texts: list[str]) -> None:
    chunks = [ChunkRecord(f"{doc_id}:{i}", doc_id, i, t, 1, None, f"{doc_id}.txt")
              for i, t in enumerate(texts)]  # fmt: skip
    doc = DocumentRecord(
        doc_id, f"{doc_id}.txt", "text/plain", f"sha-{doc_id}", len(texts), None, "t"
    )
    store.add_document(doc, chunks, emb.embed(texts))


def test_roundtrip_search_and_delete(mem_store: SQLiteStore) -> None:
    store, emb = mem_store, HashingEmbedder(512)
    add(store, emb, "d1", ["Honey bees build wax comb.", "Mangroves anchor river mud."])
    hits = store.vector_search(emb.embed(["wax comb bees"])[0], 2)
    assert hits[0][0].text.startswith("Honey bees")
    assert hits[0][0].filename == "d1.txt"
    assert store.find_by_hash("sha-d1") is not None
    assert store.delete_document("d1") is True
    assert store.delete_document("d1") is False
    assert store.all_chunks() == []
    assert store.vector_search(np.zeros(512, dtype=np.float32), 3) == []


def test_revision_increments(mem_store: SQLiteStore) -> None:
    store, emb = mem_store, HashingEmbedder(64)
    r0 = store.revision()
    add(store, emb, "d1", ["hello world"])
    assert store.revision() == r0 + 1
    store.delete_document("d1")
    assert store.revision() == r0 + 2


def test_embedder_mismatch_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "s.db")
    s1 = SQLiteStore(path)
    s1.check_embedder("hashing-512", 512)
    s1.close()
    s2 = SQLiteStore(path)
    s2.check_embedder("hashing-512", 512)
    with pytest.raises(ConfigError):
        s2.check_embedder("openai-x", 1536)
    s2.close()
