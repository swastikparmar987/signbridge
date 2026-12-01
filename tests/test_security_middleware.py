"""Tests for security headers and rate limiting (signbridge/web/security.py)."""

import importlib

import pytest
from fastapi.testclient import TestClient

from signbridge.web.security import (
    DEFAULT_RATE_LIMITS,
    SECURITY_HEADERS,
    SlidingWindowRateLimiter,
)

web_app = importlib.import_module("signbridge.web.app")


class TestSlidingWindowRateLimiter:
    def test_unlisted_routes_are_never_limited(self):
        rl = SlidingWindowRateLimiter({"/limited": 1})
        assert all(rl.check("ip", "/free", now=0.0) is None for _ in range(100))

    def test_blocks_after_limit_within_window(self):
        rl = SlidingWindowRateLimiter({"/x": 3}, window_s=60)
        assert [rl.check("ip", "/x", now=t) for t in (0, 1, 2)] == [None, None, None]
        retry = rl.check("ip", "/x", now=3)
        assert retry == pytest.approx(57.0)

    def test_window_slides(self):
        rl = SlidingWindowRateLimiter({"/x": 2}, window_s=10)
        rl.check("ip", "/x", now=0)
        rl.check("ip", "/x", now=1)
        assert rl.check("ip", "/x", now=5) is not None
        assert rl.check("ip", "/x", now=10.5) is None  # first hit has expired

    def test_clients_are_isolated(self):
        rl = SlidingWindowRateLimiter({"/x": 1})
        assert rl.check("a", "/x", now=0) is None
        assert rl.check("a", "/x", now=0) is not None
        assert rl.check("b", "/x", now=0) is None

    def test_idle_clients_are_evicted_when_full(self):
        rl = SlidingWindowRateLimiter({"/x": 5}, window_s=10, max_clients=2)
        rl.check("a", "/x", now=0)
        rl.check("b", "/x", now=0)
        rl.check("c", "/x", now=20)  # a and b are idle: evicted to make room
        assert len(rl._hits) == 1


@pytest.fixture
def client(monkeypatch):
    # fresh limiter state for each test
    monkeypatch.setattr(web_app.rate_limiter, "_hits", {})
    return TestClient(web_app.app)


def test_security_headers_on_every_response(client):
    resp = client.post("/api/nlp/smooth", json={"glosses": []})
    for name, value in SECURITY_HEADERS.items():
        assert resp.headers.get(name) == value


def test_security_headers_on_error_responses(client):
    resp = client.post("/api/tts/speak", json={"text": ""})
    assert resp.status_code == 422
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"


def test_expensive_endpoint_returns_429_with_retry_after(client):
    limit = DEFAULT_RATE_LIMITS["/api/nlp/smooth"]
    headers = {"X-Forwarded-For": "203.0.113.7"}
    for _ in range(limit):
        assert client.post("/api/nlp/smooth", json={"glosses": []}, headers=headers).status_code == 200
    blocked = client.post("/api/nlp/smooth", json={"glosses": []}, headers=headers)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert blocked.headers.get("X-Frame-Options") == "DENY"
    # a different client is unaffected
    other = client.post("/api/nlp/smooth", json={"glosses": []}, headers={"X-Forwarded-For": "198.51.100.2"})
    assert other.status_code == 200


def test_live_prediction_is_not_rate_limited():
    assert "/api/predict/sequence" not in DEFAULT_RATE_LIMITS
    assert "/api/continuous/stream" not in DEFAULT_RATE_LIMITS
