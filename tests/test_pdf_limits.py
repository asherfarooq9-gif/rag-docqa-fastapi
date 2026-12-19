"""PDF extraction is bounded in time, memory and extracted-text size (decompression bombs)."""

import sys
import time
import zlib

import pytest

from docqa import parsing
from docqa.errors import UnprocessableDocument
from docqa.parsing import PdfLimits, parse_pdf
from tests.conftest import make_pdf


def bomb_pdf(decompressed_bytes: int) -> bytes:
    """A tiny file whose single content stream inflates to `decompressed_bytes` of text."""
    row = b"A" * 1000
    stream = b"BT /F1 12 Tf 40 700 Td (" + row * (decompressed_bytes // 1000) + b") Tj ET"
    packed = zlib.compress(stream, 9)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(packed) + packed + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def test_bomb_fixture_is_actually_highly_compressible() -> None:
    data = bomb_pdf(20_000_000)
    assert len(data) < 100_000  # 20 MB of text in well under 100 KB


def test_highly_compressible_pdf_is_rejected_by_char_cap() -> None:
    start = time.perf_counter()
    with pytest.raises(UnprocessableDocument, match="character limit"):
        parse_pdf(bomb_pdf(20_000_000), PdfLimits(max_chars=100_000))
    assert time.perf_counter() - start < 20


def test_memory_cap_kills_runaway_worker() -> None:
    # Control: the same tiny limit still lets an ordinary PDF through, so the failure below is
    # the bomb hitting the cap and not the worker being unable to start.
    assert parse_pdf(make_pdf(["ok page"]), PdfLimits(memory_mb=128)).num_pages == 1
    # 128 MB address space cannot hold 40 MB of text plus pypdf's copies and the interpreter.
    with pytest.raises(UnprocessableDocument):
        parse_pdf(bomb_pdf(40_000_000), PdfLimits(max_chars=10**9, memory_mb=128))


def test_wall_clock_timeout_kills_hung_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        parsing, "_WORKER_CMD", [sys.executable, "-c", "import time; time.sleep(60)"]
    )
    start = time.perf_counter()
    with pytest.raises(UnprocessableDocument, match="time limit"):
        parse_pdf(make_pdf(["hello"]), PdfLimits(timeout_s=1.0))
    assert time.perf_counter() - start < 10


def test_worker_crash_is_a_clean_422(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        parsing,
        "_WORKER_CMD",
        [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
    )
    with pytest.raises(UnprocessableDocument, match="resource limits"):
        parse_pdf(make_pdf(["hello"]), PdfLimits())


def test_broken_worker_is_a_logged_server_error_not_a_bad_upload(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from docqa.errors import ConfigError

    monkeypatch.setattr(
        parsing, "_WORKER_CMD", [sys.executable, "-c", "raise ImportError('no pypdf here')"]
    )
    with pytest.raises(ConfigError):
        parse_pdf(make_pdf(["hello"]), PdfLimits())
    assert any("pdf worker failed" in r.getMessage() for r in caplog.records)


def test_concurrent_pdf_parsing_is_bounded(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from docqa import service as service_mod
    from docqa.config import Settings
    from docqa.errors import Busy
    from docqa.service import DocQAService

    monkeypatch.setattr(service_mod, "_PDF_SLOT_WAIT_S", 0.1)
    cfg = Settings(sqlite_path=str(tmp_path / "c.db"), pdf_max_concurrency=1, _env_file=None)  # type: ignore[call-arg]
    svc = DocQAService(cfg)
    try:
        assert svc._pdf_slots.acquire()  # another upload occupies the only worker slot
        with pytest.raises(Busy):
            svc.ingest("a.pdf", make_pdf(["hello world"]))
        svc._pdf_slots.release()
        assert svc.ingest("a.pdf", make_pdf(["hello world"])).num_pages == 1  # slot freed
        assert svc._pdf_slots.acquire(blocking=False)  # and released after the parse
    finally:
        svc.close()


def test_normal_pdf_still_parses_through_worker() -> None:
    parsed = parse_pdf(make_pdf(["Alpha page.", "Beta page."]), PdfLimits())
    assert [s.page for s in parsed.segments] == [1, 2]
    assert parsed.num_pages == 2
