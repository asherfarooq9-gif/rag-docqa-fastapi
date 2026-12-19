"""Postgres + pgvector store.

One long-lived autocommit connection, guarded by a lock, that is transparently re-opened
(once per call) when the server went away, e.g. after a database restart. Chunk rows are
inserted with a single executemany (pipelined by psycopg 3) inside one transaction.

Exercised by tests/test_pgvector_store.py, which runs when DOCQA_TEST_DATABASE_URL points at
a DISPOSABLE Postgres with the pgvector extension and is skipped otherwise.
"""

import logging
import threading
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from docqa.embeddings import Vectors
from docqa.errors import ConfigError, DuplicateDocument, embedder_version_message
from docqa.models import ChunkRecord, DocumentRecord

log = logging.getLogger(__name__)
T = TypeVar("T")
_CONNECT_TIMEOUT_S = 10

# Complete literal statements (no string building) so static analysers can verify them.
_SELECT_CHUNKS = (
    "SELECT c.id, c.doc_id, c.ordinal, c.text, c.page, c.section, d.filename "
    "FROM chunks c JOIN documents d ON d.id=c.doc_id "
)
_SELECT_DOCS = (
    "SELECT id, filename, content_type, sha256, num_chunks, num_pages, created_at FROM documents "
)


class PgVectorStore:
    def __init__(self, url: str, dim: int) -> None:
        import psycopg

        self._url = url
        self._lock = threading.RLock()
        self._dim = dim
        self._conn: Any = None
        # Extension must exist before register_vector can look up the type.
        with psycopg.connect(url, autocommit=True, connect_timeout=_CONNECT_TIMEOUT_S) as boot:
            boot.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._call(self._create_schema)

    def _connect(self) -> Any:
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self._url, autocommit=True, connect_timeout=_CONNECT_TIMEOUT_S)
        register_vector(conn)
        return conn

    def _call(self, fn: Callable[[Any], T]) -> T:
        """Run fn(conn); if the connection itself is dead (DB restart, idle kill), reconnect
        and retry once. Errors that leave a healthy connection (deadlock, cancelled query)
        are raised as-is. Caveat: if the link dies after the server committed a write but
        before we saw the reply, the retry re-runs it and reports the result of the rerun
        (e.g. an upload shows as a duplicate); no data is corrupted."""
        import psycopg

        with self._lock:
            for attempt in (0, 1):
                try:
                    if self._conn is None or self._conn.closed:
                        self._conn = self._connect()
                    return fn(self._conn)
                except (psycopg.OperationalError, psycopg.InterfaceError):
                    conn, self._conn = self._conn, None
                    if conn is not None and not (conn.closed or conn.broken):
                        self._conn = conn  # healthy connection: not a connectivity problem
                        raise
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:  # already broken: nothing to salvage
                            log.debug("closing broken connection failed", exc_info=True)
                    if attempt:
                        raise
                    log.warning("pgvector connection lost; reconnecting")
            raise AssertionError("unreachable")  # pragma: no cover

    def _create_schema(self, conn: Any) -> None:
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, filename TEXT NOT NULL,"
            " content_type TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, num_chunks INT NOT NULL,"
            " num_pages INT, created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY,"
            " doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,"
            " ordinal INT NOT NULL, text TEXT NOT NULL, page INT, section TEXT,"
            f" embedding vector({int(self._dim)}) NOT NULL)"  # int() - never interpolate raw input
        )

    def check_embedder(self, name: str, dim: int, version: str) -> None:
        ident = f"{name}|{dim}"

        def run(conn: Any) -> None:
            row = conn.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
            vrow = conn.execute("SELECT value FROM meta WHERE key='embedder_version'").fetchone()
            if row is None:
                conn.execute("INSERT INTO meta VALUES ('embedder', %s)", (ident,))
                conn.execute("INSERT INTO meta VALUES ('embedder_version', %s)", (version,))
                return
            if row[0] != ident:
                raise ConfigError(f"Store built with embedder '{row[0]}', configured '{ident}'.")
            if vrow is None:
                has_docs = conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone()
                if has_docs and not name.startswith("openai-"):
                    raise ConfigError(embedder_version_message(None, version))
                conn.execute("INSERT INTO meta VALUES ('embedder_version', %s)", (version,))
            elif vrow[0] != version:
                raise ConfigError(embedder_version_message(vrow[0], version))

        self._call(run)

    def revision(self) -> int:
        def run(conn: Any) -> int:
            row = conn.execute("SELECT value FROM meta WHERE key='revision'").fetchone()
            return int(row[0]) if row else 0

        return self._call(run)

    @staticmethod
    def _bump(conn: Any) -> None:
        conn.execute(
            "INSERT INTO meta VALUES ('revision', '1') ON CONFLICT (key) DO UPDATE "
            "SET value = (meta.value::int + 1)::text"
        )

    def add_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None:
        import psycopg.errors

        try:
            self._call(lambda conn: self._insert_document(conn, doc, chunks, vectors))
        except psycopg.errors.UniqueViolation as exc:  # concurrent upload of the same bytes
            raise DuplicateDocument("This exact file has already been uploaded.") from exc

    def _insert_document(
        self, conn: Any, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None:
        rows = [
            (c.id, c.doc_id, c.ordinal, c.text, c.page, c.section,
             np.asarray(vectors[i], dtype=np.float32))
            for i, c in enumerate(chunks)
        ]  # fmt: skip
        with conn.transaction():
            conn.execute(
                "INSERT INTO documents (id, filename, content_type, sha256, num_chunks, num_pages, "
                "created_at) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (doc.id, doc.filename, doc.content_type, doc.sha256, doc.num_chunks,
                 doc.num_pages, doc.created_at),
            )  # fmt: skip
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (id, doc_id, ordinal, text, page, section, embedding)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    rows,
                )
            self._bump(conn)

    def delete_document(self, doc_id: str) -> bool:
        def run(conn: Any) -> bool:
            with conn.transaction():
                cur = conn.execute("DELETE FROM documents WHERE id=%s", (doc_id,))
                if cur.rowcount:
                    self._bump(conn)
                return bool(cur.rowcount)

        return self._call(run)

    def list_documents(self) -> list[DocumentRecord]:
        rows = self._call(
            lambda conn: conn.execute(_SELECT_DOCS + "ORDER BY created_at, id").fetchall()
        )
        return [DocumentRecord(*r) for r in rows]

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        row = self._call(
            lambda conn: conn.execute(_SELECT_DOCS + "WHERE sha256=%s", (sha256,)).fetchone()
        )
        return None if row is None else DocumentRecord(*row)

    def all_chunks(self) -> list[ChunkRecord]:
        rows = self._call(
            lambda conn: conn.execute(_SELECT_CHUNKS + "ORDER BY c.doc_id, c.ordinal").fetchall()
        )
        return [ChunkRecord(*r) for r in rows]

    def vector_search(self, query: Vectors, k: int) -> list[tuple[ChunkRecord, float]]:
        vec = np.asarray(query, dtype=np.float32)
        rows = self._call(
            lambda conn: conn.execute(
                "SELECT c.id, c.doc_id, c.ordinal, c.text, c.page, c.section, d.filename, "
                "1 - (c.embedding <=> %s) AS cos "
                "FROM chunks c JOIN documents d ON d.id=c.doc_id "
                "ORDER BY c.embedding <=> %s LIMIT %s",
                (vec, vec, k),
            ).fetchall()
        )
        return [(ChunkRecord(*r[:7]), float(r[7])) for r in rows]

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
