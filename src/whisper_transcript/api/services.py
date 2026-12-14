"""Shared application services, attached to ``app.state``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from fastapi import HTTPException, Request

from whisper_transcript.api.jobs import Job, JobContext, JobManager, JobStatus
from whisper_transcript.api.storage import MediaItem, MediaStore
from whisper_transcript.core.config import AppConfig, ModelSpec
from whisper_transcript.core.engines import Capability
from whisper_transcript.core.languages import to_code
from whisper_transcript.core.models import ModelManager
from whisper_transcript.core.transcribe import DecodeOptions


@dataclass
class Services:
    config: AppConfig
    models: ModelManager
    media: MediaStore
    jobs: JobManager

    @classmethod
    def create(cls, config: AppConfig) -> "Services":
        srv = config.server
        return cls(
            config=config,
            models=ModelManager(config),
            media=MediaStore(
                root=srv.upload_dir,
                ttl_seconds=srv.media_ttl_minutes * 60,
                max_bytes=srv.max_upload_mb * 1024 * 1024,
            ),
            jobs=JobManager(),
        )

    def resolve_model(self, model_id: str | None) -> ModelSpec:
        spec = self.config.whisper.get_model(model_id or self.config.whisper.default_model_id)
        if spec is None:
            raise HTTPException(404, f"Unknown model '{model_id}'")
        return spec

    def require_media(self, media_id: str) -> MediaItem:
        item = self.media.get(media_id)
        if item is None:
            raise HTTPException(404, f"Media '{media_id}' not found or expired")
        return item

    def submit_transcription(
        self,
        item: MediaItem,
        spec: ModelSpec,
        language: str | None,
        task: str,
        low_vram: bool,
        beam_size: int | None = None,
        vad_filter: bool = False,
    ) -> Job:
        try:
            code = to_code(language)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if vad_filter and Capability.VAD not in self.models.capabilities(spec):
            raise HTTPException(400, f"Model '{spec.id}' does not support VAD filtering")

        options = DecodeOptions(language=code, task=task, beam_size=beam_size, vad_filter=vad_filter)
        params = {
            "model": spec.id,
            "backend": spec.backend.value,
            "language": language or None,
            "task": task,
            "low_vram": low_vram,
            "beam_size": beam_size,
            "vad_filter": vad_filter,
        }

        def run(ctx: JobContext):
            ctx.set_status(JobStatus.LOADING_MODEL)
            engine = self.models.get_engine(spec, low_vram=low_vram)
            samples = np.load(item.samples_path)
            return engine.transcribe(
                samples, options, on_progress=ctx.progress, should_cancel=ctx.cancelled
            )

        return self.jobs.submit(item.id, item.filename, params, run)

    def close(self) -> None:
        self.jobs.shutdown()
        self.media.close()


def get_services(request: Request) -> Services:
    return request.app.state.services
