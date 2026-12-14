from __future__ import annotations

import asyncio
import json
from pathlib import PurePath

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from whisper_transcript.api.jobs import Job, JobStatus
from whisper_transcript.api.routes.media import store_upload
from whisper_transcript.api.schemas import (
    ErrorResponse,
    Task,
    Transcription,
    TranscriptionRequest,
    TranscriptionResult,
)
from whisper_transcript.api.services import Services, get_services
from whisper_transcript.core.export import MEDIA_TYPES, ExportFormat, export

router = APIRouter(tags=["transcriptions"])

NOT_FOUND = {404: {"model": ErrorResponse}}
SSE_POLL_SECONDS = 0.25


def to_schema(job: Job) -> Transcription:
    result = None
    if job.result is not None:
        result = TranscriptionResult.model_validate(job.result.to_dict())
    return Transcription(
        id=job.id,
        media_id=job.media_id,
        filename=job.filename,
        model=job.params["model"],
        backend=job.params["backend"],
        language=job.params["language"],
        task=job.params["task"],
        beam_size=job.params["beam_size"],
        vad_filter=job.params["vad_filter"],
        status=job.status,
        progress=job.progress,
        processed_seconds=job.processed_seconds,
        duration=job.duration,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        result=result,
    )


def require_job(services: Services, job_id: str) -> Job:
    job = services.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Transcription '{job_id}' not found")
    return job


def export_response(job: Job, fmt: ExportFormat) -> Response:
    if job.status != JobStatus.COMPLETED or job.result is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Transcription is {job.status.value}")
    stem = PurePath(job.filename).stem or "transcription"
    return Response(
        export(job.result, fmt),
        media_type=f"{MEDIA_TYPES[fmt]}; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}.{fmt}"'},
    )


@router.post(
    "/transcriptions",
    response_model=Transcription,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a transcription of an uploaded media file",
    responses={400: {"model": ErrorResponse}, **NOT_FOUND},
)
def create_transcription(
    req: TranscriptionRequest, services: Services = Depends(get_services)
) -> Transcription:
    item = services.require_media(req.media_id)
    spec = services.resolve_model(req.model)
    job = services.submit_transcription(
        item, spec, req.language, req.task, req.low_vram, req.beam_size, req.vad_filter
    )
    return to_schema(job)


@router.get("/transcriptions", response_model=list[Transcription])
def list_transcriptions(services: Services = Depends(get_services)) -> list[Transcription]:
    return [to_schema(j) for j in services.jobs.list()]


@router.get("/transcriptions/{job_id}", response_model=Transcription, responses=NOT_FOUND)
def get_transcription(job_id: str, services: Services = Depends(get_services)) -> Transcription:
    return to_schema(require_job(services, job_id))


@router.delete(
    "/transcriptions/{job_id}",
    response_model=Transcription,
    summary="Cancel a queued or running transcription",
    responses=NOT_FOUND,
)
def cancel_transcription(job_id: str, services: Services = Depends(get_services)) -> Transcription:
    require_job(services, job_id)
    return to_schema(services.jobs.cancel(job_id))


@router.get(
    "/transcriptions/{job_id}/events",
    summary="Server-Sent Events stream of job updates",
    description=(
        "Emits an `update` event carrying a `Transcription` object whenever the job "
        "changes, and closes after the job reaches a final state."
    ),
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}, **NOT_FOUND},
)
async def transcription_events(
    job_id: str, request: Request, services: Services = Depends(get_services)
) -> StreamingResponse:
    job = require_job(services, job_id)

    async def stream():
        seen = -1
        while True:
            if await request.is_disconnected():
                return
            if job.version != seen:
                seen = job.version
                payload = to_schema(job).model_dump_json()
                yield f"event: update\ndata: {payload}\n\n"
                if job.status.finished:
                    return
            await asyncio.sleep(SSE_POLL_SECONDS)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get(
    "/transcriptions/{job_id}/export",
    summary="Download the transcript",
    response_class=Response,
    responses={
        200: {"content": {m: {} for m in MEDIA_TYPES.values()}},
        409: {"model": ErrorResponse},
        **NOT_FOUND,
    },
)
def export_transcription(
    job_id: str,
    format: ExportFormat = Query("txt"),
    services: Services = Depends(get_services),
) -> Response:
    return export_response(require_job(services, job_id), format)


@router.post(
    "/transcribe",
    summary="Upload and transcribe in a single blocking call",
    description="Convenience endpoint for scripts. Returns the transcript in the requested format.",
    response_class=Response,
    responses={
        200: {"content": {m: {} for m in MEDIA_TYPES.values()}},
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def transcribe_sync(
    file: UploadFile,
    model: str | None = Form(None),
    language: str | None = Form(None),
    task: Task = Form("transcribe"),
    low_vram: bool = Form(True),
    beam_size: int | None = Form(None, ge=1, le=10),
    vad_filter: bool = Form(False),
    format: ExportFormat = Form("json"),
    services: Services = Depends(get_services),
) -> Response:
    spec = services.resolve_model(model)
    item = store_upload(services, file)
    try:
        job = services.submit_transcription(
            item, spec, language or None, task, low_vram, beam_size, vad_filter
        )
        job.future.result()
        if job.status != JobStatus.COMPLETED:
            raise HTTPException(500, job.error or f"Transcription {job.status.value}")
        return export_response(job, format)
    finally:
        services.media.delete(item.id)
