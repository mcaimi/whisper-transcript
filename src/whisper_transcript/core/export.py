"""Transcript export formats."""

from __future__ import annotations

import json
from typing import Literal

from .transcribe import TranscriptionResult

ExportFormat = Literal["txt", "md", "srt", "vtt", "json"]

MEDIA_TYPES: dict[str, str] = {
    "txt": "text/plain",
    "md": "text/markdown",
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "json": "application/json",
}


def _clock(seconds: float, ms_sep: str | None = None) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    base = f"{h:02d}:{m:02d}:{s:02d}"
    return f"{base}{ms_sep}{ms:03d}" if ms_sep else base


def to_text(result: TranscriptionResult) -> str:
    return result.text + "\n"


def to_markdown(result: TranscriptionResult) -> str:
    lines = []
    for seg in result.segments:
        text = seg.text.strip()
        if text:
            lines.append(f"**[{_clock(seg.start)} - {_clock(seg.end)}]** {text}")
    return "\n\n".join(lines) + "\n" if lines else to_text(result)


def to_srt(result: TranscriptionResult) -> str:
    blocks = []
    for i, seg in enumerate((s for s in result.segments if s.text.strip()), start=1):
        blocks.append(
            f"{i}\n{_clock(seg.start, ',')} --> {_clock(seg.end, ',')}\n{seg.text.strip()}\n"
        )
    return "\n".join(blocks)


def to_vtt(result: TranscriptionResult) -> str:
    blocks = ["WEBVTT\n"]
    for seg in result.segments:
        if seg.text.strip():
            blocks.append(
                f"{_clock(seg.start, '.')} --> {_clock(seg.end, '.')}\n{seg.text.strip()}\n"
            )
    return "\n".join(blocks)


def to_json(result: TranscriptionResult) -> str:
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2)


_EXPORTERS = {
    "txt": to_text,
    "md": to_markdown,
    "srt": to_srt,
    "vtt": to_vtt,
    "json": to_json,
}


def export(result: TranscriptionResult, fmt: ExportFormat) -> str:
    return _EXPORTERS[fmt](result)
