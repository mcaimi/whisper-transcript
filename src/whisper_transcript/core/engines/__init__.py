"""Inference backends.

Each engine wraps a loaded model and turns a 16 kHz mono signal into a
:class:`~whisper_transcript.core.transcribe.TranscriptionResult`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np

from whisper_transcript.core.transcribe import (
    CancelCheck,
    DecodeOptions,
    ProgressCallback,
    TranscriptionResult,
)


class Capability(str, Enum):
    BEAM_SEARCH = "beam_search"
    VAD = "vad"
    LANGUAGE_DETECTION = "language_detection"


@dataclass(frozen=True)
class Runtime:
    """Where and how a model runs."""

    device: str
    precision: str


class Engine(Protocol):
    def transcribe(
        self,
        samples: np.ndarray,
        options: DecodeOptions,
        on_progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> TranscriptionResult: ...


__all__ = ["Capability", "Engine", "Runtime"]
