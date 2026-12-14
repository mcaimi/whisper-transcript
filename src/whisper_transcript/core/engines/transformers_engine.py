"""HuggingFace transformers backend (PyTorch: CUDA, MPS or CPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from whisper_transcript.core.device import Accelerator
from whisper_transcript.core.engines import Capability, Runtime
from whisper_transcript.core.transcribe import (
    CancelCheck,
    DecodeOptions,
    ProgressCallback,
    TranscriptionResult,
    transcribe,
)

CAPABILITIES = frozenset({Capability.BEAM_SEARCH, Capability.LANGUAGE_DETECTION})
DEFAULT_BEAM_SIZE = 1


def runtime(accelerator: Accelerator) -> Runtime:
    return Runtime(device=accelerator.device, precision=accelerator.dtype_name)


class TransformersEngine:
    capabilities = CAPABILITIES

    def __init__(self, pipe: Any):
        self.pipe = pipe

    @classmethod
    def load(cls, path: Path, accelerator: Accelerator, low_vram: bool) -> "TransformersEngine":
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        dtype = accelerator.dtype
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(path),
            device_map="auto",
            dtype=dtype,
            low_cpu_mem_usage=low_vram,
            use_safetensors=True,
        )
        processor = AutoProcessor.from_pretrained(str(path))
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            dtype=dtype,
        )
        return cls(pipe)

    def transcribe(
        self,
        samples: np.ndarray,
        options: DecodeOptions,
        on_progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> TranscriptionResult:
        return transcribe(
            self.pipe,
            samples,
            language=options.language,
            task=options.task,
            beam_size=options.beam_size or DEFAULT_BEAM_SIZE,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )
