"""Pure-ASGI access control, so rejected requests are answered before any body is read.

* ApiKeyMiddleware: `X-API-Key` (constant-time compare) on every path except /health, plus a
  per-client token-bucket rate limiter keyed on the API key (valid keys) or the peer IP
  (everything else, so wrong-key guessing is throttled too).
* BodyLimitMiddleware: counts request bytes as they stream, so chunked uploads cannot bypass
  the limit and nothing is spooled past it.

Client IP is the socket peer. Behind a reverse proxy every request shares the proxy's IP:
put the limiter at the proxy as well, or send the API key (which keys its own bucket).
"""

import hashlib
import hmac
import json
import threading
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

PUBLIC_PATHS = frozenset({"/health"})


def keys_match(provided: str, expected: str) -> bool:
    """Constant-time compare; hashing first makes the comparison length-independent."""
    a = hashlib.sha256(provided.encode()).digest()
    b = hashlib.sha256(expected.encode()).digest()
    return hmac.compare_digest(a, b)


class TokenBucketLimiter:
    """In-memory token bucket per client. `burst` tokens, refilled at `per_minute / 60` /s."""

    def __init__(
        self,
        per_minute: float,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ) -> None:
        self._rate = per_minute / 60.0
        self._burst = float(burst)
        self._clock = clock
        self._max = max_clients
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_seen)
        self._lock = threading.Lock()

    def acquire(self, key: str) -> float:
        """Return 0.0 if the request may proceed, else seconds until a token is available."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self._burst, now))
            tokens = min(self._burst, tokens + (now - last) * self._rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                wait = 0.0
            else:
                self._buckets[key] = (tokens, now)
                wait = (1.0 - tokens) / self._rate
            if len(self._buckets) > self._max:
                self._evict(now)
        return wait

    def _evict(self, now: float) -> None:
        # Drop clients that have refilled completely (idle), then the stalest if still full.
        idle = [
            k
            for k, (t, seen) in self._buckets.items()
            if t + (now - seen) * self._rate >= self._burst
        ]
        for k in idle:
            del self._buckets[k]
        while len(self._buckets) > self._max:
            del self._buckets[min(self._buckets, key=lambda k: self._buckets[k][1])]


async def send_json(
    send: Send,
    status: int,
    error: str,
    detail: str,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"error": error, "detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *(headers or []),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _header(scope: Scope, name: bytes) -> str | None:
    for k, v in scope["headers"]:
        if k == name:
            return str(v.decode("latin-1"))
    return None


class ApiKeyMiddleware:
    def __init__(
        self, app: ASGIApp, api_key: str | None, limiter: TokenBucketLimiter | None
    ) -> None:
        self.app = app
        self._key = api_key
        self._limiter = limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        provided = _header(scope, b"x-api-key")
        authed = self._key is None or (provided is not None and keys_match(provided, self._key))
        if self._limiter is not None:
            if authed and provided is not None:
                client = "key:" + hashlib.sha256(provided.encode()).hexdigest()[:16]
            else:
                peer = scope.get("client")
                client = "ip:" + (peer[0] if peer else "unknown")
            wait = self._limiter.acquire(client)
            if wait > 0:
                retry = str(max(1, int(wait + 0.999)))
                await send_json(
                    send, 429, "rate_limited", "Too many requests.",
                    [(b"retry-after", retry.encode())],
                )  # fmt: skip
                return
        if not authed:
            await send_json(
                send, 401, "unauthorized", "A valid X-API-Key header is required.",
                [(b"www-authenticate", b"ApiKey")],
            )  # fmt: skip
            return
        await self.app(scope, receive, send)
