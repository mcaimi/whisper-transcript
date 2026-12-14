"""Long-form Whisper transcription with globally consistent timestamps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal

import numpy as np

from .audio import INFERENCE_SAMPLE_RATE
from .languages import to_code

WINDOW_DURATION = 30.0
# a window must advance at least this far, otherwise the full window is consumed
MIN_ADVANCE = 5.0

Task = Literal["transcribe", "translate"]
ProgressCallback = Callable[[float, float], None]
CancelCheck = Callable[[], bool]


class TranscriptionCancelled(Exception):
    pass


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class DecodeOptions:
    # Whisper language code; None lets the model detect it
    language: str | None = None
    task: Task = "transcribe"
    # None selects the backend default
    beam_size: int | None = None
    # skip non-speech regions (backends with VAD support only)
    vad_filter: bool = False


@dataclass
class TranscriptionResult:
    text: str
    segments: list[Segment] = field(default_factory=list)
    duration: float = 0.0
    language: str | None = None
    task: Task = "transcribe"
    detected_language: str | None = None
    language_probability: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _as_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _detected_language(prediction: dict) -> str | None:
    """Language reported by the pipeline (``return_language=True``), as a code."""
    for piece in prediction.get("chunks") or []:
        name = piece.get("language")
        if name:
            try:
                return to_code(name)
            except ValueError:
                return None
    return None


def segments_from_prediction(prediction: dict, window_length: float) -> list[Segment]:
    """Normalise pipeline output into segments relative to the window start."""
    segments: list[Segment] = []
    for piece in prediction.get("chunks") or []:
        ts = piece.get("timestamp") or (None, None)
        start = _as_float(ts[0]) if len(ts) > 0 else None
        end = _as_float(ts[1]) if len(ts) > 1 else None
        start = 0.0 if start is None else min(start, window_length)
        # the final segment of a window often has an open end
        end = window_length if end is None else min(end, window_length)
        segments.append(Segment(start=start, end=max(start, end), text=piece.get("text", "")))
    if not segments and prediction.get("text", "").strip():
        segments.append(Segment(0.0, window_length, prediction["text"]))
    return segments


def select_segments(
    segments: list[Segment], window_length: float, is_last: bool
) -> tuple[list[Segment], float]:
    """Pick the segments to keep from a window and how far to advance.

    Unless this is the final window, the last segment is assumed to be cut off
    by the window boundary: it is discarded and the next window starts where it
    began, so the sentence is decoded again in full.
    """
    if is_last or len(segments) < 2:
        return segments, window_length
    resume = segments[-1].start
    if resume < MIN_ADVANCE:
        return segments, window_length
    return segments[:-1], resume


def transcribe(
    pipe: Callable[..., dict],
    samples: np.ndarray,
    *,
    language: str | None = None,
    task: Task = "transcribe",
    beam_size: int | None = None,
    sample_rate: int = INFERENCE_SAMPLE_RATE,
    on_progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
) -> TranscriptionResult:
    """Run Whisper over a 16 kHz mono signal of any length.

    Long audio is decoded in sequential 30 second windows. Each window starts at
    the beginning of the last incomplete segment of the previous one, which
    avoids both cut words and duplicated text at window boundaries.
    """
    generate_kwargs: dict[str, Any] = {"task": task}
    if language:
        generate_kwargs["language"] = language
    if beam_size and beam_size > 1:
        generate_kwargs["num_beams"] = beam_size
    detected: str | None = None

    total = samples.shape[-1]
    duration = total / sample_rate
    window = int(WINDOW_DURATION * sample_rate)
    segments: list[Segment] = []
    pos = 0

    while pos < total:
        if should_cancel and should_cancel():
            raise TranscriptionCancelled()
        if on_progress:
            on_progress(pos / sample_rate, duration)

        chunk = samples[pos : pos + window]
        length = chunk.shape[-1] / sample_rate
        offset = pos / sample_rate
        prediction = pipe(
            {"raw": np.ascontiguousarray(chunk), "sampling_rate": sample_rate},
            return_timestamps=True,
            return_language=language is None,
            generate_kwargs=dict(generate_kwargs),
        )
        if detected is None:
            detected = _detected_language(prediction)
        found = segments_from_prediction(prediction, length)
        keep, advance = select_segments(found, length, is_last=pos + window >= total)
        segments.extend(Segment(s.start + offset, s.end + offset, s.text) for s in keep)
        pos += max(1, int(round(advance * sample_rate)))

    if on_progress:
        on_progress(duration, duration)

    return TranscriptionResult(
        text="".join(s.text for s in segments).strip(),
        segments=segments,
        duration=duration,
        language=language,
        task=task,
        detected_language=detected,
    )
