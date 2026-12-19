"""The body limit must hold for chunked requests (no Content-Length) and before parsing."""

import http.client
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.config import Settings

LIMIT = 1000
OVERHEAD = 64 * 1024


def make(tmp_path: Path) -> Settings:
    return Settings(  # type: ignore[call-arg]
        sqlite_path=str(tmp_path / "s.db"), max_upload_bytes=LIMIT, _env_file=None
    )


def chunks(total: int, size: int = 4096) -> Iterator[bytes]:
    sent = 0
    while sent < total:
        yield b"a" * min(size, total - sent)
        sent += size


MULTI_HEAD = (
    b'--B\r\nContent-Disposition: form-data; name="file"; filename="x.txt"\r\n'
    b"Content-Type: text/plain\r\n\r\n"
)


def multipart(total: int) -> Iterator[bytes]:
    yield MULTI_HEAD
    yield from chunks(total)
    yield b"\r\n--B--\r\n"


def test_chunked_oversize_upload_is_413_and_never_spooled(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from starlette.requests import Request

    seen = [0]
    orig = Request.stream

    async def spy(self):  # type: ignore[no-untyped-def]
        async for chunk in orig(self):
            seen[0] += len(chunk)
            yield chunk

    monkeypatch.setattr(Request, "stream", spy)
    total = OVERHEAD + LIMIT + 500_000
    with TestClient(create_app(make(tmp_path))) as c:
        r = c.post(
            "/documents",
            content=multipart(total),  # generator => chunked, no Content-Length
            headers={"content-type": "multipart/form-data; boundary=B"},
        )
        assert r.status_code == 413
        assert r.json()["error"] == "upload_too_large"
        assert c.get("/documents").json() == []
    # The app never saw more than the limit, so nothing beyond it was parsed or spooled.
    assert seen[0] <= OVERHEAD + LIMIT


def test_content_length_oversize_is_413(tmp_path: Path) -> None:
    with TestClient(create_app(make(tmp_path))) as c:
        r = c.post("/documents", files={"file": ("big.txt", b"a" * 200_000, "text/plain")})
        assert r.status_code == 413


def test_chunked_body_under_limit_still_works(tmp_path: Path) -> None:
    with TestClient(create_app(make(tmp_path))) as c:
        r = c.post(
            "/documents",
            content=multipart(500),
            headers={"content-type": "multipart/form-data; boundary=B"},
        )
        assert r.status_code == 201


def test_non_upload_routes_have_a_small_cap(tmp_path: Path) -> None:
    with TestClient(create_app(make(tmp_path))) as c:
        big = c.post(
            "/query", content=chunks(200_000), headers={"content-type": "application/json"}
        )
        assert big.status_code == 413


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_real_server_chunked_413_before_full_body(tmp_path: Path) -> None:
    """Over a real socket with real chunked framing, the server answers 413 early."""
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(make(tmp_path)), host="127.0.0.1", port=port, log_level="error")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.putrequest("POST", "/documents")
        conn.putheader("Content-Type", "multipart/form-data; boundary=B")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        status = None
        try:
            for part in multipart(5_000_000):  # far past the limit
                conn.send(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            conn.send(b"0\r\n\r\n")
        except OSError:
            pass  # server closed on us after answering 413: expected
        status = conn.getresponse().status
        assert status == 413
    finally:
        server.should_exit = True
        t.join(timeout=5)
