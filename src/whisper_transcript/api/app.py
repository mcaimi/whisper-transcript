"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from whisper_transcript.api.routes import media, system, transcriptions
from whisper_transcript.api.routes.system import APP_VERSION
from whisper_transcript.api.services import Services
from whisper_transcript.core.config import PACKAGE_DIR, AppConfig, get_config

STATIC_DIR = PACKAGE_DIR / "static"

DESCRIPTION = """
Speech-to-text transcription and translation using OpenAI Whisper models.

Typical flow:

1. `POST /api/media` to upload a file and get its `id`
2. `POST /api/transcriptions` with that `media_id` to queue a job
3. follow `GET /api/transcriptions/{id}/events` (SSE) or poll `GET /api/transcriptions/{id}`
4. `GET /api/transcriptions/{id}/export?format=srt` to download the result

`POST /api/transcribe` does all of the above in one blocking request.
"""


def create_app(config: AppConfig | None = None, services: Services | None = None) -> FastAPI:
    config = config or get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or Services.create(config)
        try:
            yield
        finally:
            app.state.services.close()

    app = FastAPI(
        title="Whisper Transcript API",
        version=APP_VERSION,
        description=DESCRIPTION,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    if config.server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.server.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    for router in (system.router, media.router, transcriptions.router):
        app.include_router(router, prefix="/api")

    _mount_frontend(app, STATIC_DIR)
    return app


def _mount_frontend(app: FastAPI, static_dir: Path) -> None:
    index = static_dir / "index.html"
    if not index.is_file():
        logging.getLogger(__name__).warning(
            "Web UI not found in %s; serving the API only", static_dir
        )
        return

    if (static_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        candidate = (static_dir / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(static_dir.resolve()):
            return FileResponse(candidate)
        return FileResponse(index)
