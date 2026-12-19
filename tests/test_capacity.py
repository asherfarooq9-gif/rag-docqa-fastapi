"""Chunk caps and per-request embedding budget are enforced before any embedding spend."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.config import Settings
from docqa.embeddings import HashingEmbedder, Vectors
from docqa.errors import CapacityExceeded
from docqa.service import DocQAService

TEXT = ("Honey bees build wax comb in the hive. " * 40).encode()


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(64)
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> Vectors:
        self.calls += 1
        return super().embed(texts)


def svc(tmp_path: Path, **kw: object) -> tuple[DocQAService, CountingEmbedder]:
    s = Settings(  # type: ignore[call-arg]
        sqlite_path=str(tmp_path / "c.db"), chunk_tokens=50, chunk_overlap=10, _env_file=None, **kw
    )
    emb = CountingEmbedder()
    return DocQAService(s, embedder=emb), emb


def test_per_document_cap(tmp_path: Path) -> None:
    s, emb = svc(tmp_path, max_chunks_per_doc=2)
    with pytest.raises(CapacityExceeded, match="DOCQA_MAX_CHUNKS_PER_DOC"):
        s.ingest("a.txt", TEXT)
    assert emb.calls == 0 and s.list_documents() == []


def test_total_cap_counts_existing_chunks(tmp_path: Path) -> None:
    s, emb = svc(tmp_path)
    first = s.ingest("a.txt", TEXT)
    s.settings = s.settings.model_copy(update={"max_total_chunks": first.num_chunks + 1})
    calls = emb.calls
    with pytest.raises(CapacityExceeded, match="DOCQA_MAX_TOTAL_CHUNKS"):
        s.ingest("b.txt", TEXT + b" different")
    assert emb.calls == calls  # nothing embedded for the rejected upload
    s.delete(first.id)
    s.ingest("b.txt", TEXT + b" different")  # room again after deleting


def test_embedding_budget_per_request(tmp_path: Path) -> None:
    s, emb = svc(tmp_path, max_embed_chars_per_request=100)
    with pytest.raises(CapacityExceeded, match="EMBED_CHARS"):
        s.ingest("a.txt", TEXT)
    assert emb.calls == 0


def test_api_maps_cap_to_413(tmp_path: Path) -> None:
    s = Settings(  # type: ignore[call-arg]
        sqlite_path=str(tmp_path / "a.db"), chunk_tokens=50, chunk_overlap=10,
        max_chunks_per_doc=1, _env_file=None,
    )  # fmt: skip
    with TestClient(create_app(s)) as c:
        r = c.post("/documents", files={"file": ("a.txt", TEXT, "text/plain")})
        assert r.status_code == 413
        assert r.json()["error"] == "capacity_exceeded"
        assert "DOCQA_MAX_CHUNKS_PER_DOC" in r.json()["detail"]
