"""Request and response models exposed through the OpenAPI schema."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from whisper_transcript.api.jobs import JobStatus
from whisper_transcript.core.config import Backend
from whisper_transcript.core.engines import Capability
from whisper_transcript.core.models import ModelStatus

Task = Literal["transcribe", "translate"]


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class DeviceInfo(BaseModel):
    device: str = Field(examples=["cuda"])
    dtype: str = Field(examples=["float16"])


class ModelInfo(BaseModel):
    id: str = Field(examples=["whisper-tiny"])
    name: str = Field(examples=["Whisper Tiny"])
    repo_id: str = Field(examples=["openai/whisper-tiny"])
    backend: Backend
    device: str = Field(description="Device the model runs on", examples=["cuda"])
    precision: str = Field(
        description="Weights dtype (transformers) or compute type (faster-whisper)",
        examples=["float16", "int8"],
    )
    capabilities: list[Capability]
    default_beam_size: int
    status: ModelStatus
    error: str | None = None


class AppInfo(BaseModel):
    version: str
    device: DeviceInfo = Field(description="PyTorch accelerator")
    backends: list[Backend] = Field(description="Installed inference backends")
    default_model: str
    models: list[ModelInfo]
    languages: list[str]
    tasks: list[Task]
    accepted_formats: list[str]
    max_upload_mb: int


class MediaInfo(BaseModel):
    id: str
    filename: str
    channels: int
    sample_rate: int
    duration: float = Field(description="Duration in seconds")
    samples: int
    codec: str | None
    bit_rate: float | None
    inference_sample_rate: int = Field(description="Sample rate of the signal fed to the model")


class Waveform(BaseModel):
    sample_rate: int
    duration: float
    min: list[float]
    max: list[float]


class TranscriptionRequest(BaseModel):
    media_id: str
    model: str | None = Field(None, description="Model id; defaults to the configured model")
    language: str | None = Field(
        None, description="Source language name or code (e.g. 'English', 'en'); omit to auto-detect"
    )
    task: Task = "transcribe"
    low_vram: bool = True
    beam_size: int | None = Field(
        None, ge=1, le=10, description="Beam width; omit for the model's default"
    )
    vad_filter: bool = Field(
        False, description="Skip non-speech regions (models with the 'vad' capability)"
    )


class Segment(BaseModel):
    start: float
    end: float
    text: str


class TranscriptionResult(BaseModel):
    text: str
    segments: list[Segment]
    duration: float
    language: str | None = Field(description="Requested language code")
    task: Task
    detected_language: str | None = Field(None, description="Language code reported by the model")
    language_probability: float | None = None


class Transcription(BaseModel):
    id: str
    media_id: str
    filename: str
    model: str
    backend: Backend
    language: str | None
    task: Task
    beam_size: int | None
    vad_filter: bool
    status: JobStatus
    progress: float = Field(ge=0, le=1)
    processed_seconds: float = Field(description="Audio processed so far, in seconds")
    duration: float = Field(description="Total audio duration, in seconds (0 until started)")
    error: str | None = None
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: TranscriptionResult | None = None


class ErrorResponse(BaseModel):
    detail: str
