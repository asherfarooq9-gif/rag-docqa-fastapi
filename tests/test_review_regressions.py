"""Regression tests for issues found in the security/code review."""

import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from docqa.answering import AnswerService
from docqa.chunking import chunk_segment
from docqa.config import Settings
from docqa.embeddings import HashingEmbedder
from docqa.errors import DuplicateDocument
from docqa.models import ChunkRecord, DocumentRecord, ScoredChunk, Segment
from docqa.parsing import parse_markdown
from docqa.retrieval import HybridRetriever
from docqa.service import DocQAService
from docqa.stores.sqlite_store import SQLiteStore
from docqa.text import terms
from docqa.uploads import validate_upload

ROOT = Path(__file__).resolve().parent.parent


def test_markdown_heading_parse_is_linear() -> None:
    start = time.perf_counter()
    parse_markdown(("# a" + " " * 1500 + "b\ntext\n").encode())
    assert time.perf_counter() - start < 0.5


def test_markdown_heading_edge_cases() -> None:
    doc = parse_markdown(b"## Title ##   \nbody\n#nospace\n")
    assert doc.segments[0].section == "Title"
    assert "#nospace" in doc.segments[0].text


def test_long_unbroken_word_is_split_into_bounded_chunks() -> None:
    pieces = chunk_segment(Segment("x" * 50_000), 50, 10)
    assert len(pieces) > 1
    assert max(len(p.text) for p in pieces) <= 50 * 102


def test_long_filename_keeps_extension() -> None:
    up = validate_upload("a" * 130 + ".pdf", b"%PDF-1.4", 1000)
    assert up.kind == "pdf"
    assert up.filename.endswith(".pdf")
    assert len(up.filename) <= 120


def test_terms_keep_non_ascii_words() -> None:
    assert terms("Привет мир") == ["привет", "мир"]
    assert terms("café") == ["café"]
    assert terms("北京") == ["北京"]


def test_chunk_overlap_must_be_below_chunk_tokens() -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_tokens=20, chunk_overlap=30, _env_file=None)  # type: ignore[call-arg]


class _Fixed:
    name = "fixed"

    def __init__(self, text: str) -> None:
        self._text = text

    def answer(self, question: str, passages: list[ScoredChunk]) -> str:
        return self._text


def test_forged_citation_marker_is_removed_from_answer() -> None:
    chunk = ChunkRecord(
        "aaaaaaaaaaaa:0", "aaaaaaaaaaaa", 0, "river delta silt", None, None, "f.txt"
    )

    class R:
        def retrieve(self, q: str, k: int) -> list[ScoredChunk]:
            return [ScoredChunk(chunk, 1.0)]

    llm = _Fixed("Silt is deposited [bbbbbbbbbbbb:9] in deltas [aaaaaaaaaaaa:0].")
    res = AnswerService(R(), llm, 0.1).query("river delta silt", 3)  # type: ignore[arg-type]
    assert res.answerable
    assert "bbbbbbbbbbbb" not in res.answer
    assert "[aaaaaaaaaaaa:0]" in res.answer
    assert [c.chunk_id for c in res.citations] == ["aaaaaaaaaaaa:0"]


def test_concurrent_duplicate_upload_is_409_not_500(settings: Settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    svc = DocQAService(settings)
    try:
        monkeypatch.setattr(svc.store, "find_by_hash", lambda sha: None)  # simulate lost race
        svc.ingest("a.txt", b"hello river delta world")
        with pytest.raises(DuplicateDocument):
            svc.ingest("b.txt", b"hello river delta world")
    finally:
        svc.close()


def test_bm25_snapshot_is_consistent_under_rebuild() -> None:
    store = SQLiteStore(":memory:")
    emb = HashingEmbedder(64)
    for i in range(5):
        cid = f"{i:012x}"
        text = f"river delta silt number{i} extra words here"
        doc = DocumentRecord(cid, f"{cid}.txt", "text/plain", f"s{i}", 1, None, "t")
        chunk = ChunkRecord(f"{cid}:0", cid, 0, text, None, None, "f")
        store.add_document(doc, [chunk], emb.embed([text]))
    r = HybridRetriever(store, emb)
    r._ensure_bm25()
    assert r._bm25 is not None
    old_scores = r._bm25.get_scores

    def get_scores_during_rebuild(q: list[str]) -> object:
        # Another request deletes documents and rebuilds the shared index mid-scoring.
        store.delete_document(f"{4:012x}")
        store.delete_document(f"{3:012x}")
        r._ensure_bm25()
        return old_scores(q)

    r._bm25.get_scores = get_scores_during_rebuild  # type: ignore[method-assign]
    hits = r._bm25_ranking("number4 number3")  # must not raise IndexError
    assert {c.id for c, _ in hits} <= {f"{i:012x}:0" for i in range(5)}


def test_bm25_scores_positive_for_tiny_corpus() -> None:
    store = SQLiteStore(":memory:")
    emb = HashingEmbedder(64)
    text = "river delta silt"
    doc = DocumentRecord("a" * 12, "f.txt", "text/plain", "s", 1, None, "t")
    store.add_document(
        doc, [ChunkRecord("a" * 12 + ":0", "a" * 12, 0, text, None, None, "f")], emb.embed([text])
    )
    assert HybridRetriever(store, emb)._bm25_ranking("river silt")
    store.close()


def test_ci_workflow_has_least_privilege_permissions() -> None:
    wf = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "permissions:" in wf
    assert "contents: read" in wf


def test_compose_binds_db_to_loopback_and_pins_sqlite_path() -> None:
    compose = (ROOT / "docker-compose.yml").read_text()
    assert '"5432:5432"' not in compose
    assert "127.0.0.1:5432:5432" in compose
    assert "DOCQA_SQLITE_PATH: /data/docqa.sqlite3" in compose


def test_compose_publishes_every_port_on_loopback_by_default() -> None:
    import re

    compose = (ROOT / "docker-compose.yml").read_text()
    published = re.findall(r'ports:\s*\["([^"]+)"\]', compose)
    assert len(published) == 3  # app, app-pgvector, db
    for spec in published:
        assert spec.startswith(("${DOCQA_BIND:-127.0.0.1}:", "127.0.0.1:")), spec


def test_supply_chain_references_are_pinned() -> None:
    import re

    wf = (ROOT / ".github/workflows/ci.yml").read_text()
    for ref in re.findall(r"uses:\s*(\S+)", wf):
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), f"unpinned action: {ref}"
    for path in (".github/workflows/ci.yml", "Dockerfile", "docker-compose.yml"):
        text = (ROOT / path).read_text()
        for image in re.findall(r"(?:^FROM|image:)\s+(\S+)", text, flags=re.M):
            assert re.search(r"@sha256:[0-9a-f]{64}$", image), f"{path}: unpinned image {image}"


def test_no_default_database_password_in_repo() -> None:
    for path in ("docker-compose.yml", ".github/workflows/ci.yml", ".env.example", "README.md"):
        assert "docqa:docqa@" not in (ROOT / path).read_text(), path
