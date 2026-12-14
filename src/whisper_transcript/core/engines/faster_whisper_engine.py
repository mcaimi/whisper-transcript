"""faster-whisper backend (CTranslate2: CUDA or CPU).

Requires the optional ``faster`` extra. CTranslate2 has no Metal backend, so on
Apple Silicon models run on the CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from whisper_transcript.core.audio import INFERENCE_SAMPLE_RATE
from whisper_transcript.core.config import FasterWhisperConfig
from whisper_transcript.core.engines import Capability, Runtime
from whisper_transcript.core.transcribe import (
    CancelCheck,
    DecodeOptions,
    ProgressCallback,
    Segment,
    TranscriptionCancelled,
    TranscriptionResult,
)

CAPABILITIES = frozenset({Capability.BEAM_SEARCH, Capability.VAD, Capability.LANGUAGE_DETECTION})
DEFAULT_BEAM_SIZE = 5


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def runtime(compute_type: str | None, low_vram: bool) -> Runtime:
    if _cuda_available():
        return Runtime("cuda", compute_type or ("int8_float16" if low_vram else "float16"))
    return Runtime("cpu", compute_type or "int8")


class FasterWhisperEngine:
    capabilities = CAPABILITIES

    def __init__(self, model: Any):
        self.model = model

    @classmethod
    def load(
        cls,
        path: Path,
        rt: Runtime,
        settings: FasterWhisperConfig,
    ) -> "FasterWhisperEngine":
        from faster_whisper import WhisperModel

        model = WhisperModel(
            str(path),
            device=rt.device,
            compute_type=rt.precision,
            cpu_threads=settings.cpu_threads,
            num_workers=settings.num_workers,
            local_files_only=True,
        )
        return cls(model)

    def transcribe(
        self,
        samples: np.ndarray,
        options: DecodeOptions,
        on_progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> TranscriptionResult:
        duration = samples.shape[-1] / INFERENCE_SAMPLE_RATE
        if on_progress:
            on_progress(0.0, duration)

        # segments are produced lazily while iterating
        pieces, info = self.model.transcribe(
            np.ascontiguousarray(samples, dtype=np.float32),
            language=options.language,
            task=options.task,
            beam_size=options.beam_size or DEFAULT_BEAM_SIZE,
            vad_filter=options.vad_filter,
        )

        segments: list[Segment] = []
        for piece in pieces:
            if should_cancel and should_cancel():
                raise TranscriptionCancelled()
            segments.append(Segment(float(piece.start), float(piece.end), piece.text))
            if on_progress:
                on_progress(min(float(piece.end), duration), duration)

        if should_cancel and should_cancel():
            raise TranscriptionCancelled()
        if on_progress:
            on_progress(duration, duration)

        return TranscriptionResult(
            text="".join(s.text for s in segments).strip(),
            segments=segments,
            duration=duration,
            language=options.language,
            task=options.task,
            detected_language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
        )
