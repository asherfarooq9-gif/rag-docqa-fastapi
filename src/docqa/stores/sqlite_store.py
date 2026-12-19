"""Default store: SQLite for metadata + float32 blobs, numpy for exact cosine search.

Exact brute-force search is O(N*dim) per query - perfectly fine up to ~100k chunks
and removes any need for an ANN index or server. Beyond that, use the pgvector store.
"""

import sqlite3
import threading

import numpy as np

from docqa.embeddings import Vectors
from docqa.errors import ConfigError, DuplicateDocument, embedder_version_message
from docqa.models import ChunkRecord, DocumentRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, filename TEXT NOT NULL, content_type TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE, num_chunks INTEGER NOT NULL,
    num_pages INTEGER, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER, section TEXT,
    embedding BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""
# Complete literal statements (no string building) so static analysers can verify them.
_SELECT_CHUNKS = (
    "SELECT c.id, c.doc_id, c.ordinal, c.text, c.page, c.section, d.filename "
    "FROM chunks c JOIN documents d ON d.id=c.doc_id "
)
_SELECT_DOCS = (
    "SELECT id, filename, content_type, sha256, num_chunks, num_pages, created_at FROM documents "
)


def _chunk(row: tuple[object, ...]) -> ChunkRecord:
    return ChunkRecord(*row)  # type: ignore[arg-type]


class SQLiteStore:
    def __init__(self, path: str) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._cache: tuple[int, list[str], Vectors] | None = None

    def _meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def check_embedder(self, name: str, dim: int, version: str) -> None:
        with self._lock:
            existing = self._meta("embedder")
            stored_version = self._meta("embedder_version")
            if existing is None:
                with self._conn:
                    self._conn.execute(
                        "INSERT INTO meta VALUES ('embedder', ?)", (f"{name}|{dim}",)
                    )
                    self._conn.execute(
                        "INSERT INTO meta VALUES ('embedder_version', ?)", (version,)
                    )
                return
            if existing != f"{name}|{dim}":
                raise ConfigError(
                    f"Store was built with embedder '{existing}' but '{name}|{dim}' is configured. "
                    "Use a new store or re-ingest."
                )
            if stored_version is None:
                has_docs = self._conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone()
                # OpenAI vectors never depended on our tokeniser, so an unstamped OpenAI
                # store is still valid; only the hashing embedder's vectors changed.
                if has_docs and not name.startswith("openai-"):
                    raise ConfigError(embedder_version_message(None, version))
                with self._conn:
                    self._conn.execute(
                        "INSERT INTO meta VALUES ('embedder_version', ?)", (version,)
                    )
            elif stored_version != version:
                raise ConfigError(embedder_version_message(stored_version, version))

    def revision(self) -> int:
        with self._lock:
            return int(self._meta("revision") or 0)

    def _bump(self) -> None:
        self._conn.execute(
            "INSERT INTO meta VALUES ('revision', '1') ON CONFLICT(key) DO UPDATE "
            "SET value = CAST(value AS INTEGER) + 1"
        )

    def add_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None:
        try:
            self._insert_document(doc, chunks, vectors)
        except sqlite3.IntegrityError as exc:  # concurrent upload of the same bytes
            raise DuplicateDocument("This exact file has already been uploaded.") from exc

    def _insert_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO documents (id, filename, content_type, sha256, num_chunks, num_pages, "
                "created_at) VALUES (?,?,?,?,?,?,?)",
                (doc.id, doc.filename, doc.content_type, doc.sha256, doc.num_chunks,
                 doc.num_pages, doc.created_at),
            )  # fmt: skip
            self._conn.executemany(
                "INSERT INTO chunks (id, doc_id, ordinal, text, page, section, embedding) "
                "VALUES (?,?,?,?,?,?,?)",
                [
                    (c.id, c.doc_id, c.ordinal, c.text, c.page, c.section,
                     vectors[i].astype(np.float32).tobytes())
                    for i, c in enumerate(chunks)
                ],
            )  # fmt: skip
            self._bump()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            if cur.rowcount:
                self._bump()
            return cur.rowcount > 0

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(_SELECT_DOCS + "ORDER BY created_at, id").fetchall()
        return [DocumentRecord(*r) for r in rows]

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(_SELECT_DOCS + "WHERE sha256=?", (sha256,)).fetchone()
        return None if row is None else DocumentRecord(*row)

    def all_chunks(self) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute(_SELECT_CHUNKS + "ORDER BY c.doc_id, c.ordinal").fetchall()
        return [_chunk(r) for r in rows]

    def _matrix(self) -> tuple[list[str], Vectors]:
        rev = self.revision()
        if self._cache is None or self._cache[0] != rev:
            rows = self._conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            ids = [r[0] for r in rows]
            matrix = (
                np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                if rows
                else np.zeros((0, 0), dtype=np.float32)
            )
            self._cache = (rev, ids, matrix)
        return self._cache[1], self._cache[2]

    def vector_search(self, query: Vectors, k: int) -> list[tuple[ChunkRecord, float]]:
        with self._lock:
            ids, matrix = self._matrix()
            if not ids:
                return []
            scores = matrix @ query  # rows are unit-norm, so dot product == cosine
            top = np.argsort(-scores)[:k]
            marks = ",".join("?" * len(top))
            rows = self._conn.execute(
                _SELECT_CHUNKS + f"WHERE c.id IN ({marks})",
                [ids[i] for i in top],
            ).fetchall()
        by_id = {r[0]: _chunk(r) for r in rows}
        return [(by_id[ids[i]], float(scores[i])) for i in top]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
