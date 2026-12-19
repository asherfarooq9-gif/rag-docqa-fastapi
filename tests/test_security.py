"""Access control: API key, rate limiting, safe-by-default exposure, health privacy."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.config import Settings
from docqa.errors import ConfigError
from docqa.main import _cli_host
from docqa.security import TokenBucketLimiter, keys_match

KEY = "k" * 32


def make(tmp_path: Path, **kw: object) -> Settings:
    return Settings(sqlite_path=str(tmp_path / "s.db"), _env_file=None, **kw)  # type: ignore[call-arg]


@pytest.fixture
def authed(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(make(tmp_path, api_key=KEY))) as c:
        yield c


ROUTES = [
    ("get", "/documents"),
    ("post", "/documents"),
    ("delete", "/documents/0123456789ab"),
    ("post", "/query"),
    ("get", "/health/details"),
    ("get", "/docs"),
    ("get", "/openapi.json"),
]


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_every_route_but_health_requires_key(authed: TestClient, method: str, path: str) -> None:
    r = authed.request(method, path)
    assert r.status_code == 401
    assert r.json()["error"] == "unauthorized"
    assert authed.request(method, path, headers={"X-API-Key": "wrong" * 8}).status_code == 401


def test_valid_key_and_public_health(authed: TestClient) -> None:
    h = {"X-API-Key": KEY}
    assert authed.get("/documents", headers=h).status_code == 200
    assert authed.get("/health/details", headers=h).json()["embedder"].startswith("hashing")
    r = authed.get("/health")  # no key: status only, nothing about providers or contents
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_keys_match_is_exact() -> None:
    assert keys_match("abc", "abc")
    assert not keys_match("abc", "abcd")
    assert not keys_match("", "abc")


def test_rate_limit_per_key_and_429_retry_after(tmp_path: Path) -> None:
    s = make(tmp_path, api_key=KEY, rate_limit_per_minute=60, rate_limit_burst=3)
    with TestClient(create_app(s)) as c:
        h = {"X-API-Key": KEY}
        assert [c.get("/documents", headers=h).status_code for _ in range(3)] == [200] * 3
        r = c.get("/documents", headers=h)
        assert r.status_code == 429
        assert int(r.headers["retry-after"]) >= 1
        assert c.get("/health").status_code == 200  # liveness is never throttled


def test_failed_key_guessing_is_throttled_by_ip(tmp_path: Path) -> None:
    s = make(tmp_path, api_key=KEY, rate_limit_per_minute=60, rate_limit_burst=2)
    with TestClient(create_app(s)) as c:
        codes = [
            c.get("/documents", headers={"X-API-Key": f"bad{i}"}).status_code for i in range(4)
        ]
        assert codes == [401, 401, 429, 429]


def test_token_bucket_refill_and_isolation() -> None:
    now = [0.0]
    lim = TokenBucketLimiter(60, 2, clock=lambda: now[0])
    assert lim.acquire("a") == 0 and lim.acquire("a") == 0
    assert lim.acquire("a") == pytest.approx(1.0)
    assert lim.acquire("b") == 0  # separate client
    now[0] = 1.0
    assert lim.acquire("a") == 0  # one token refilled


def test_token_bucket_memory_is_bounded() -> None:
    now = [0.0]
    lim = TokenBucketLimiter(60, 2, clock=lambda: now[0], max_clients=50)
    for i in range(500):
        now[0] += 0.001
        lim.acquire(f"c{i}")
    assert len(lim._buckets) <= 50


def test_rate_limit_can_be_disabled(tmp_path: Path) -> None:
    with TestClient(create_app(make(tmp_path, rate_limit_per_minute=0))) as c:
        assert all(c.get("/documents").status_code == 200 for _ in range(100))


def test_refuses_exposed_start_without_key(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="DOCQA_API_KEY"):
        create_app(make(tmp_path, host="0.0.0.0"))  # noqa: S104


def test_exposed_start_ok_with_key_or_explicit_optout(tmp_path: Path) -> None:
    create_app(make(tmp_path, host="0.0.0.0", api_key=KEY))  # noqa: S104
    create_app(make(tmp_path, host="0.0.0.0", auth_disabled=True))  # noqa: S104
    create_app(make(tmp_path, host="::1"))
    create_app(make(tmp_path, host="localhost"))


def test_bad_key_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="at least"):
        create_app(make(tmp_path, api_key="short"))
    with pytest.raises(ConfigError, match="contradictory"):
        create_app(make(tmp_path, api_key=KEY, auth_disabled=True))


def test_cli_host_override_is_detected() -> None:
    assert _cli_host(["uvicorn", "docqa.main:app", "--host", "0.0.0.0"]) == "0.0.0.0"  # noqa: S104
    assert _cli_host(["uvicorn", "--host=10.0.0.1"]) == "10.0.0.1"
    assert _cli_host(["pytest"]) is None


def test_blank_api_key_means_unset(tmp_path: Path) -> None:
    assert make(tmp_path, api_key="  ").api_key is None


def test_header_spoofing_cannot_dodge_the_limiter_when_auth_is_off(tmp_path: Path) -> None:
    s = make(tmp_path, rate_limit_per_minute=60, rate_limit_burst=2)
    with TestClient(create_app(s)) as c:
        codes = [c.get("/documents", headers={"X-API-Key": f"r{i}"}).status_code for i in range(4)]
        assert codes == [200, 200, 429, 429]


def test_uvicorn_host_env_is_honoured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from docqa.main import build_app

    monkeypatch.setenv("DOCQA_SQLITE_PATH", str(tmp_path / "u.db"))
    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")  # noqa: S104
    monkeypatch.delenv("DOCQA_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="DOCQA_API_KEY"):
        build_app(["uvicorn"])
