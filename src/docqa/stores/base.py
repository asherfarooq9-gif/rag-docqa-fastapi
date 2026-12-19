"""The storage contract. Retrieval only needs: add/delete documents, list all chunks
(for the in-process BM25 index), nearest-neighbour search, and a revision counter so
caches know when to rebuild."""

from typing import Protocol

from docqa.embeddings import Vectors
from docqa.models import ChunkRecord, DocumentRecord


class VectorStore(Protocol):
    def check_embedder(self, name: str, dim: int, version: str) -> None:
        """Pin the embedder identity and version; raise ConfigError if they differ from what
        built the existing index (mixing embedding spaces silently ruins retrieval). A store
        that holds documents but carries no version stamp is refused too."""
        ...

    def add_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord], vectors: Vectors
    ) -> None: ...

    def delete_document(self, doc_id: str) -> bool: ...

    def list_documents(self) -> list[DocumentRecord]: ...

    def find_by_hash(self, sha256: str) -> DocumentRecord | None: ...

    def all_chunks(self) -> list[ChunkRecord]: ...

    def vector_search(self, query: Vectors, k: int) -> list[tuple[ChunkRecord, float]]:
        """`query` is shape (dim,). Returns (chunk, cosine) best-first."""
        ...

    def revision(self) -> int: ...

    def close(self) -> None: ...
