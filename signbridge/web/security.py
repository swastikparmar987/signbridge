"""HTTP hardening for the SignBridge API: security headers and per-client rate limiting."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict, Mapping, Optional, Tuple

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

SECURITY_HEADERS: Mapping[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    # The API only returns JSON, audio and video: nothing in it may run scripts or be framed.
    "Content-Security-Policy": "default-src 'none'; media-src 'self'; frame-ancestors 'none'",
}

# Expensive endpoints (external LLM calls, speech synthesis, video decoding) and their
# allowance per client per minute. Live landmark prediction is cheap and stays unlimited.
DEFAULT_RATE_LIMITS: Mapping[str, int] = {
    "/api/nlp/smooth": 90,
    "/api/tts/speak": 60,
    "/api/predict/video": 12,
}


class SlidingWindowRateLimiter:
    """In-memory sliding-window limiter keyed by (client, route). Thread-safe."""

    def __init__(self, limits: Mapping[str, int], window_s: float = 60.0, max_clients: int = 10_000):
        self.limits = dict(limits)
        self.window_s = window_s
        self.max_clients = max_clients
        self._hits: Dict[Tuple[str, str], Deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client: str, path: str, now: Optional[float] = None) -> Optional[float]:
        """Record a hit. Returns None if allowed, else the seconds until the next slot frees."""
        limit = self.limits.get(path)
        if limit is None:
            return None
        now = time.monotonic() if now is None else now
        key = (client, path)
        with self._lock:
            if key not in self._hits and len(self._hits) >= self.max_clients:
                self._evict_idle(now)
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= limit:
                return max(0.0, self.window_s - (now - hits[0]))
            hits.append(now)
            return None

    def _evict_idle(self, now: float) -> None:
        stale = [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window_s]
        for k in stale:
            del self._hits[k]


def client_id(request: Request) -> str:
    """Best-effort client identity: first X-Forwarded-For hop (set by the proxy), else the socket peer."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class SecurityMiddleware(BaseHTTPMiddleware):
    """Adds security headers to every response and rate-limits expensive endpoints."""

    def __init__(self, app, limiter: SlidingWindowRateLimiter):
        super().__init__(app)
        self.limiter = limiter

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.method == "POST":
            retry_after = self.limiter.check(client_id(request), request.url.path)
            if retry_after is not None:
                response: Response = JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please wait a moment and try again."},
                    headers={"Retry-After": str(int(retry_after) + 1)},
                )
                return self._harden(response)
        return self._harden(await call_next(request))

    @staticmethod
    def _harden(response: Response) -> Response:
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response
