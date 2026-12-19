"""Integration test for the pgvector store.

Use a DISPOSABLE database: the test drops docqa tables before and after.
Skipped unless DOCQA_TEST_DATABASE_URL points at a Postgres with pgvector available, e.g.
    DOCQA_TEST_DATABASE_URL=postgresql://<user>:<password>@localhost:5432/<db> \
        pytest tests/test_pgvector_store.py
Tests marked "unit" below need no database.
"""

import os
import uuid
from typing import Any

import pytest

from docqa.embeddings import HashingEmbedder
from docqa.errors import DuplicateDocument
from docqa.models import ChunkRecord, DocumentRecord
from tests.test_store import add

URL = os.environ.get("DOCQA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="DOCQA_TEST_DATABASE_URL not set")


def _reset() -> None:
    import psycopg

    assert URL
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, meta CASCADE")


@needs_db
def test_pgvector_roundtrip() -> None:
    from docqa.stores.pgvector_store import PgVectorStore

    assert URL
    _reset()
    emb = HashingEmbedder(64)
    store = PgVectorStore(URL, emb.dim)
    doc_id = uuid.uuid4().hex[:12]
    try:
        store.check_embedder(emb.name, emb.dim, emb.version)
        r0 = store.revision()
        add(store, emb, doc_id, ["Honey bees build wax comb.", "Mangroves anchor river mud."])
        assert store.revision() == r0 + 1
        hits = store.vector_search(emb.embed(["wax comb bees"])[0], 2)
        assert hits[0][0].text.startswith("Honey bees")
        assert any(c.id.startswith(doc_id) for c in store.all_chunks())
    finally:
        store.delete_document(doc_id)
        store.close()
        _reset()


def _fresh_store(dim: int = 64) -> Any:
    from docqa.stores.pgvector_store import PgVectorStore

    assert URL
    _reset()
    store = PgVectorStore(URL, dim)
    store.check_embedder("t", dim, "1")
    return store


@needs_db
def test_store_survives_database_connection_loss() -> None:
    """Simulates a DB restart: the server kills our backend; the next call must reconnect."""
    import psycopg

    assert URL
    emb = HashingEmbedder(64)
    store = _fresh_store()
    try:
        add(store, emb, "d1", ["Honey bees build wax comb."])
        with psycopg.connect(URL, autocommit=True) as admin:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE pid <> pg_backend_pid() AND datname = current_database()"
            )
        assert len(store.list_documents()) == 1  # reconnected transparently
        add(store, emb, "d2", ["Mangroves anchor river mud."])  # writes work after reconnect
        assert store.revision() == 2
    finally:
        store.close()
        _reset()


@needs_db
def test_duplicate_hash_raises_duplicate_document_on_real_postgres() -> None:
    emb = HashingEmbedder(64)
    store = _fresh_store()
    try:
        add(store, emb, "d1", ["Honey bees build wax comb."])
        doc = DocumentRecord("d2", "d2.txt", "text/plain", "sha-d1", 1, None, "t")  # same sha
        chunk = ChunkRecord("d2:0", "d2", 0, "other", 1, None, "d2.txt")
        with pytest.raises(DuplicateDocument):
            store.add_document(doc, [chunk], emb.embed(["other"]))
        assert [d.id for d in store.list_documents()] == ["d1"]  # failed insert rolled back
        assert store.revision() == 1
    finally:
        store.close()
        _reset()


@needs_db
def test_many_chunks_roundtrip() -> None:
    emb = HashingEmbedder(64)
    store = _fresh_store()
    try:
        texts = [f"chunk number {i} about topic{i}" for i in range(400)]
        add(store, emb, "big", texts)
        assert len(store.all_chunks()) == 400
        assert store.revision() == 1
    finally:
        store.close()
        _reset()


class _FakeTx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: object) -> None:
        return None


class _FakeCursor:
    def __init__(self, log: list[tuple[str, int]]) -> None:
        self.log = log

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def executemany(self, sql: str, rows: list[Any]) -> None:
        self.log.append(("executemany", len(rows)))


class _FakeConn:
    def __init__(self) -> None:
        self.log: list[tuple[str, int]] = []

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.log)

    def execute(self, sql: str, params: Any = None) -> None:
        self.log.append(("execute", 0))


def test_unit_chunks_are_inserted_with_one_batched_call() -> None:
    from docqa.stores.pgvector_store import PgVectorStore

    store = PgVectorStore.__new__(PgVectorStore)
    conn = _FakeConn()
    emb = HashingEmbedder(8)
    chunks = [ChunkRecord(f"d:{i}", "d", i, f"t{i}", None, None, "d.txt") for i in range(50)]
    doc = DocumentRecord("d", "d.txt", "text/plain", "sha", 50, None, "t")
    store._insert_document(conn, doc, chunks, emb.embed([c.text for c in chunks]))
    assert ("executemany", 50) in conn.log
    assert [k for k, _ in conn.log].count("executemany") == 1  # not 50 round trips


def test_unit_unique_violation_maps_to_duplicate_document() -> None:
    import psycopg.errors

    from docqa.stores.pgvector_store import PgVectorStore

    store = PgVectorStore.__new__(PgVectorStore)

    def boom(fn: Any) -> None:
        raise psycopg.errors.UniqueViolation("duplicate key value violates unique constraint")

    store._call = boom  # type: ignore[method-assign]
    doc = DocumentRecord("d", "d.txt", "text/plain", "sha", 0, None, "t")
    with pytest.raises(DuplicateDocument):
        store.add_document(doc, [], HashingEmbedder(8).embed([]))


def test_unit_reconnects_once_then_gives_up() -> None:
    import psycopg

    from docqa.stores.pgvector_store import PgVectorStore

    store = PgVectorStore.__new__(PgVectorStore)
    store._lock = __import__("threading").RLock()
    store._conn = None
    connects: list[int] = []

    class Conn:
        closed = False
        broken = True

        def close(self) -> None:
            self.closed = True

    def connect() -> Conn:
        connects.append(1)
        return Conn()

    store._connect = connect  # type: ignore[method-assign]
    attempts: list[int] = []

    def flaky(conn: Any) -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return "ok"

    assert store._call(flaky) == "ok"
    assert len(connects) == 2  # first connection died, second one served the retry

    def always(conn: Any) -> None:
        raise psycopg.OperationalError("down")

    with pytest.raises(psycopg.OperationalError):
        store._call(always)


def test_unit_pgvector_requires_explicit_database_url() -> None:
    from docqa.config import Settings
    from docqa.errors import ConfigError
    from docqa.factory import build_store

    with pytest.raises(ConfigError, match="DOCQA_DATABASE_URL"):
        build_store(Settings(store="pgvector", _env_file=None), 8)  # type: ignore[call-arg]


@needs_db
def test_pgvector_embedder_version_mismatch_and_legacy_store() -> None:
    from docqa.errors import ConfigError
    from docqa.stores.pgvector_store import PgVectorStore

    assert URL
    emb = HashingEmbedder(64)
    store = _fresh_store()  # stamped "t|64" / "1"
    try:
        with pytest.raises(ConfigError, match="Re-ingest"):
            store.check_embedder("t", 64, "2")
        add(store, emb, "d1", ["Honey bees build wax comb."])
        store._call(lambda c: c.execute("DELETE FROM meta WHERE key='embedder_version'"))
        with pytest.raises(ConfigError, match="no version stamp"):
            store.check_embedder("t", 64, "1")
    finally:
        store.close()
    _reset()
    fresh = PgVectorStore(URL, 64)
    try:
        fresh.check_embedder("t", 64, "1")
        fresh._call(lambda c: c.execute("DELETE FROM meta WHERE key='embedder_version'"))
        fresh.check_embedder("t", 64, "1")  # empty store: re-stamped
    finally:
        fresh.close()
        _reset()


def test_unit_healthy_connection_error_is_not_treated_as_connection_loss() -> None:
    import threading

    import psycopg

    from docqa.stores.pgvector_store import PgVectorStore

    store = PgVectorStore.__new__(PgVectorStore)
    store._lock = threading.RLock()

    class Healthy:
        closed = False
        broken = False

    conn = Healthy()
    store._conn = conn
    calls: list[int] = []

    def deadlock(c: Any) -> None:
        calls.append(1)
        raise psycopg.errors.DeadlockDetected("deadlock")

    with pytest.raises(psycopg.errors.DeadlockDetected):
        store._call(deadlock)
    assert calls == [1] and store._conn is conn  # no retry, connection kept
