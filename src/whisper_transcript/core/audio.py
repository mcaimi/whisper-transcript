"""Audio decoding and preprocessing for Whisper inference."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torchcodec.decoders import AudioDecoder

# Whisper models expect 16 kHz mono input
INFERENCE_SAMPLE_RATE = 16_000
INFERENCE_CHANNELS = 1


@dataclass
class MediaMetadata:
    channels: int
    sample_rate: int
    duration: float
    samples: int
    codec: str | None
    bit_rate: float | None


def probe(source: str | Path | bytes) -> MediaMetadata:
    """Read stream metadata without decoding the whole file."""
    md = AudioDecoder(source).metadata
    duration = float(md.duration_seconds_from_header or md.duration_seconds or 0.0)
    return MediaMetadata(
        channels=md.num_channels,
        sample_rate=md.sample_rate,
        duration=duration,
        samples=int(round(duration * md.sample_rate)),
        codec=md.codec,
        bit_rate=md.bit_rate,
    )


def load_for_inference(source: str | Path | bytes) -> np.ndarray:
    """Decode a media file into a 1D float32 array at 16 kHz mono."""
    decoder = AudioDecoder(
        source, sample_rate=INFERENCE_SAMPLE_RATE, num_channels=INFERENCE_CHANNELS
    )
    data = decoder.get_all_samples().data  # (channels, samples)
    if data.shape[0] > 1:
        data = data.mean(dim=0, keepdim=True)
    return data.squeeze(0).contiguous().numpy().astype(np.float32, copy=False)


def to_wav_bytes(samples: np.ndarray, sample_rate: int = INFERENCE_SAMPLE_RATE) -> bytes:
    """Encode a 1D float signal in [-1, 1] as 16-bit PCM WAV."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
