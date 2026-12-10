"""FastAPI application factory with strict offline/local-only safeguards."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.api.routes import router as api_router
from src.config import NilayConfig, enforce_offline_env
from src.nlp.engine import BaseAnalyzer, create_analyzer
from src.storage.database import Database
from src.storage.repository import JournalRepository

UI_DIR = Path(__file__).resolve().parent.parent / "ui"
STATIC_DIR = UI_DIR / "static"

OFFLINE_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


def create_app(
    config: NilayConfig | None = None,
    analyzer: BaseAnalyzer | None = None,
) -> FastAPI:
    """Create and configure the local Nilay FastAPI application."""
    enforce_offline_env()
    cfg = config or NilayConfig.from_env()
    db = Database(cfg.db_path)
    repo = JournalRepository(db)
    nlp_analyzer = analyzer or create_analyzer(cfg)

    app = FastAPI(
        title="Nilay — Offline TagLish Journal Auditor",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )

    app.state.config = cfg
    app.state.db = db
    app.state.repo = repo
    app.state.analyzer = nlp_analyzer

    @app.middleware("http")
    async def offline_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = OFFLINE_CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(api_router)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        return FileResponse(UI_DIR / "index.html", media_type="text/html")

    return app
