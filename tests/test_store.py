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
    s1.check_embedder("hashing-512", 512, "2")
    s1.close()
    s2 = SQLiteStore(path)
    s2.check_embedder("hashing-512", 512, "2")
    with pytest.raises(ConfigError):
        s2.check_embedder("openai-x", 1536, "1")
    s2.close()


def test_embedder_version_mismatch_fails_loudly_with_reingest_hint(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "v.db")
    s1 = SQLiteStore(path)
    s1.check_embedder("hashing-512", 512, "1")
    s1.close()
    s2 = SQLiteStore(path)
    with pytest.raises(ConfigError, match=r"(?s)version '1'.*'2'.*Re-ingest"):
        s2.check_embedder("hashing-512", 512, "2")
    s2.close()


def test_unstamped_legacy_store_with_documents_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "legacy.db")
    s = SQLiteStore(path)
    emb = HashingEmbedder(512)
    s.check_embedder(emb.name, emb.dim, emb.version)
    add(s, emb, "d1", ["Honey bees build wax comb."])
    s._conn.execute("DELETE FROM meta WHERE key='embedder_version'")  # simulate pre-stamp store
    s._conn.commit()
    s.close()
    s2 = SQLiteStore(path)
    with pytest.raises(ConfigError, match=r"no version stamp.*Re-ingest"):
        s2.check_embedder(emb.name, emb.dim, emb.version)
    s2.close()


def test_unstamped_empty_store_is_stamped(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "e.db")
    s = SQLiteStore(path)
    s.check_embedder("hashing-512", 512, "2")
    s._conn.execute("DELETE FROM meta WHERE key='embedder_version'")
    s._conn.commit()
    s.check_embedder("hashing-512", 512, "2")  # no documents: nothing to invalidate
    assert s._meta("embedder_version") == "2"
    s.close()


def test_service_refuses_store_built_by_older_embedder_version(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from docqa.config import Settings
    from docqa.service import DocQAService

    cfg = Settings(sqlite_path=str(tmp_path / "s.db"), _env_file=None)  # type: ignore[call-arg]
    svc = DocQAService(cfg)
    svc.ingest("a.txt", b"Honey bees build wax comb in the hive.")
    svc.store._conn.execute("UPDATE meta SET value='1' WHERE key='embedder_version'")  # type: ignore[attr-defined]
    svc.store._conn.commit()  # type: ignore[attr-defined]
    svc.close()
    with pytest.raises(ConfigError, match="Re-ingest"):
        DocQAService(cfg)


def test_hashing_embedder_declares_a_version() -> None:
    assert HashingEmbedder(8).version == "2"


def test_unstamped_openai_store_is_accepted_and_stamped(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "o.db")
    s = SQLiteStore(path)
    emb = HashingEmbedder(8)
    s.check_embedder("openai-x-8", 8, "1")
    add(s, emb, "d1", ["Honey bees build wax comb."])
    s._conn.execute("DELETE FROM meta WHERE key='embedder_version'")
    s._conn.commit()
    s.check_embedder("openai-x-8", 8, "1")  # vectors never depended on our tokeniser
    assert s._meta("embedder_version") == "1"
    s.close()
