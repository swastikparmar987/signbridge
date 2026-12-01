"""SignBridge FastAPI application.

Wires together middleware, static files and the API route groups. The routes live in
``signbridge.web.routes``; shared models and services are in ``signbridge.web.runtime``.
Run with: ``uvicorn signbridge.web.app:app``.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from signbridge.web import runtime
from signbridge.web.config import ASSETS_DIR, STATIC_DIR, TEMPLATES_DIR, cors_origins
from signbridge.web.routes import language, learn, personalization, recognition, system
from signbridge.web.security import DEFAULT_RATE_LIMITS, SecurityMiddleware, SlidingWindowRateLimiter

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    runtime.warm_up()
    yield


app = FastAPI(
    lifespan=_lifespan,
    title="SignBridge API & Application",
    description="Sign Language Recognition & Learning System API",
    version="1.0.0",
)

# Browser access is limited to the SignBridge web app; no cookies or credentials are used.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# Security headers on every response, rate limits on the expensive endpoints.
rate_limiter = SlidingWindowRateLimiter(DEFAULT_RATE_LIMITS)
app.add_middleware(SecurityMiddleware, limiter=rate_limiter)

# Generated speech audio and legacy assets are served as static files.
for directory in (STATIC_DIR, TEMPLATES_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

for route_group in (system, learn, recognition, language, personalization):
    app.include_router(route_group.router)
