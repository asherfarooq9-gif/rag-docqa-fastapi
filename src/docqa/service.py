"""Application service: ingestion + querying, independent of HTTP."""

import hashlib
import logging
import uuid
from datetime import UTC, datetime

from docqa.answering import AnswerService, QueryResult
from docqa.chunking import chunk_segments
from docqa.config import Settings
from docqa.embeddings import Embedder
from docqa.errors import DocumentNotFound, DuplicateDocument, UnprocessableDocument
from docqa.factory import build_embedder, build_llm, build_store
from docqa.llm import LLM
from docqa.models import ChunkRecord, DocumentRecord
from docqa.parsing import parse_document
from docqa.retrieval import HybridRetriever, OverlapReranker
from docqa.stores.base import VectorStore
from docqa.uploads import validate_upload

log = logging.getLogger(__name__)


class DocQAService:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or build_embedder(settings)
        self.store = store or build_store(settings, self.embedder.dim)
        self.store.check_embedder(self.embedder.name, self.embedder.dim)
        self.llm = llm or build_llm(settings)
        retriever = HybridRetriever(
            self.store, self.embedder, OverlapReranker(), settings.candidate_k
        )
        self._answers = AnswerService(retriever, self.llm, settings.min_confidence)

    def ingest(self, raw_filename: str | None, data: bytes) -> DocumentRecord:
        upload = validate_upload(raw_filename, data, self.settings.max_upload_bytes)
        sha = hashlib.sha256(data).hexdigest()
        if self.store.find_by_hash(sha):
            raise DuplicateDocument("This exact file has already been uploaded.")
        parsed = parse_document(upload.kind, data, self.settings.max_pdf_pages)
        pieces = chunk_segments(
            parsed.segments, self.settings.chunk_tokens, self.settings.chunk_overlap
        )
        if not pieces:
            raise UnprocessableDocument("No text could be extracted.")
        doc_id = uuid.uuid4().hex[:12]
        chunks = [
            ChunkRecord(f"{doc_id}:{i}", doc_id, i, p.text, p.page, p.section, upload.filename)
            for i, p in enumerate(pieces)
        ]
        vectors = self.embedder.embed([c.text for c in chunks])
        doc = DocumentRecord(
            doc_id, upload.filename, upload.content_type, sha, len(chunks), parsed.num_pages,
            datetime.now(UTC).isoformat(timespec="seconds"),
        )  # fmt: skip
        self.store.add_document(doc, chunks, vectors)
        log.info("ingested", extra={"ctx": {"doc_id": doc_id, "chunks": len(chunks)}})
        return doc

    def delete(self, doc_id: str) -> None:
        if not self.store.delete_document(doc_id):
            raise DocumentNotFound(f"No document with id '{doc_id}'.")

    def list_documents(self) -> list[DocumentRecord]:
        return self.store.list_documents()

    def query(self, question: str, top_k: int | None = None) -> QueryResult:
        return self._answers.query(question, top_k or self.settings.top_k)

    def close(self) -> None:
        self.store.close()
