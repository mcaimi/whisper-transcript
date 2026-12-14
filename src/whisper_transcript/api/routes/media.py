from __future__ import annotations

from pathlib import PurePath

from fastapi import APIRouter, Depends, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse

from whisper_transcript.api.schemas import ErrorResponse, MediaInfo, Waveform
from whisper_transcript.api.services import Services, get_services
from whisper_transcript.api.storage import MediaItem, UploadTooLarge
from whisper_transcript.core import analysis, audio

router = APIRouter(prefix="/media", tags=["media"])

NOT_FOUND = {404: {"model": ErrorResponse}}


def media_info(item: MediaItem) -> MediaInfo:
    md = item.metadata
    return MediaInfo(
        id=item.id,
        filename=item.filename,
        channels=md.channels,
        sample_rate=md.sample_rate,
        duration=md.duration,
        samples=md.samples,
        codec=md.codec,
        bit_rate=md.bit_rate,
        inference_sample_rate=audio.INFERENCE_SAMPLE_RATE,
    )


def store_upload(services: Services, file: UploadFile) -> MediaItem:
    filename = PurePath(file.filename or "upload").name
    ext = PurePath(filename).suffix.lstrip(".").lower()
    accepted = services.config.features.supported_formats
    if ext not in accepted:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type '.{ext}'. Accepted: {', '.join(accepted)}",
        )
    try:
        return services.media.add(filename, file.file)
    except UploadTooLarge:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File exceeds {services.config.server.max_upload_mb} MB",
        )
    except Exception as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Cannot decode media: {e}")


@router.post(
    "",
    response_model=MediaInfo,
    status_code=status.HTTP_201_CREATED,
    summary="Upload an audio or video file",
    responses={413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def upload_media(file: UploadFile, services: Services = Depends(get_services)) -> MediaInfo:
    return media_info(store_upload(services, file))


@router.get("/{media_id}", response_model=MediaInfo, responses=NOT_FOUND)
def get_media(media_id: str, services: Services = Depends(get_services)) -> MediaInfo:
    return media_info(services.require_media(media_id))


@router.delete("/{media_id}", status_code=status.HTTP_204_NO_CONTENT, responses=NOT_FOUND)
def delete_media(media_id: str, services: Services = Depends(get_services)) -> Response:
    if not services.media.delete(media_id):
        raise HTTPException(404, f"Media '{media_id}' not found or expired")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{media_id}/audio",
    summary="16 kHz mono WAV rendition used for inference",
    response_class=FileResponse,
    responses={200: {"content": {"audio/wav": {}}}, **NOT_FOUND},
)
def get_audio(media_id: str, services: Services = Depends(get_services)) -> FileResponse:
    item = services.require_media(media_id)
    return FileResponse(item.ensure_preview(), media_type="audio/wav")


@router.get("/{media_id}/waveform", response_model=Waveform, responses=NOT_FOUND)
def get_waveform(
    media_id: str,
    points: int = Query(1000, ge=10, le=10_000),
    services: Services = Depends(get_services),
) -> Waveform:
    item = services.require_media(media_id)
    samples = item.load_samples()
    lo, hi = analysis.waveform_peaks(samples, points)
    return Waveform(
        sample_rate=audio.INFERENCE_SAMPLE_RATE,
        duration=samples.shape[-1] / audio.INFERENCE_SAMPLE_RATE,
        min=lo,
        max=hi,
    )


@router.get(
    "/{media_id}/spectrogram",
    summary="Spectrogram image (time on x, frequency 0 - 8 kHz on y)",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}, **NOT_FOUND},
)
def get_spectrogram(
    media_id: str,
    kind: analysis.SpectrogramKind = "power",
    services: Services = Depends(get_services),
) -> Response:
    item = services.require_media(media_id)
    png = analysis.spectrogram_png(item.load_samples(), kind=kind)
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})
