"""Postgres + pgvector store.

STATUS: implemented against psycopg 3 / pgvector-python docs; exercised only by the
integration test in tests/test_pgvector_store.py, which runs when DOCQA_TEST_DATABASE_URL
points at a Postgres with the pgvector extension and is skipped otherwise.
"""

import threading
from typing import Any

import numpy as np

from docqa.embeddings import Vectors
from docqa.errors import ConfigError, DuplicateDocument
from docqa.models import ChunkRecord, DocumentRecord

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
        from pgvector.psycopg import register_vector

        self._lock = threading.RLock()
        self._dim = dim
        # Extension must exist before register_vector can look up the type.
        with psycopg.connect(url, autocommit=True) as boot:
            boot.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._conn: Any = psycopg.connect(url, autocommit=True)
        register_vector(self._conn)
        self._conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, filename TEXT NOT NULL,"
            " content_type TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, num_chunks INT NOT NULL,"
            " num_pages INT, created_at TEXT NOT NULL)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY,"
            " doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,"
            " ordinal INT NOT NULL, text TEXT NOT NULL, page INT, section TEXT,"
            f" embedding vector({int(dim)}) NOT NULL)"  # int() - never interpolate raw input
        )

    def check_embedder(self, name: str, dim: int) -> None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
            ident = f"{name}|{dim}"
            if row is None:
                self._conn.execute("INSERT INTO meta VALUES ('embedder', %s)", (ident,))
            elif row[0] != ident:
                raise ConfigError(f"Store built with embedder '{row[0]}', configured '{ident}'.")

    def revision(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key='revision'").fetchone()
            return int(row[0]) if row else 0

    def _bump(self) -> None:
        self._conn.execute(
            "INSERT INTO meta VALUES ('revision', '1') ON CONFLICT (key) DO UPDATE "
            "SET value = (meta.value::int + 1)::text"
        )

    def add_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None:
        import psycopg.errors

        try:
            self._insert_document(doc, chunks, vectors)
        except psycopg.errors.UniqueViolation as exc:  # concurrent upload of the same bytes
            raise DuplicateDocument("This exact file has already been uploaded.") from exc

    def _insert_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None:
        with self._lock, self._conn.transaction():
            self._conn.execute(
                "INSERT INTO documents (id, filename, content_type, sha256, num_chunks, num_pages, "
                "created_at) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (doc.id, doc.filename, doc.content_type, doc.sha256, doc.num_chunks,
                 doc.num_pages, doc.created_at),
            )  # fmt: skip
            for i, c in enumerate(chunks):
                self._conn.execute(
                    "INSERT INTO chunks (id, doc_id, ordinal, text, page, section, embedding)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (c.id, c.doc_id, c.ordinal, c.text, c.page, c.section,
                     np.asarray(vectors[i], dtype=np.float32)),
                )  # fmt: skip
            self._bump()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, self._conn.transaction():
            cur = self._conn.execute("DELETE FROM documents WHERE id=%s", (doc_id,))
            if cur.rowcount:
                self._bump()
            return bool(cur.rowcount)

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(_SELECT_DOCS + "ORDER BY created_at, id").fetchall()
        return [DocumentRecord(*r) for r in rows]

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                _SELECT_DOCS + "WHERE sha256=%s",
                (sha256,),
            ).fetchone()
        return None if row is None else DocumentRecord(*row)

    def all_chunks(self) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute(_SELECT_CHUNKS + "ORDER BY c.doc_id, c.ordinal").fetchall()
        return [ChunkRecord(*r) for r in rows]

    def vector_search(self, query: Vectors, k: int) -> list[tuple[ChunkRecord, float]]:
        vec = np.asarray(query, dtype=np.float32)
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.doc_id, c.ordinal, c.text, c.page, c.section, d.filename, "
                "1 - (c.embedding <=> %s) AS cos "
                "FROM chunks c JOIN documents d ON d.id=c.doc_id "
                "ORDER BY c.embedding <=> %s LIMIT %s",
                (vec, vec, k),
            ).fetchall()
        return [(ChunkRecord(*r[:7]), float(r[7])) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
