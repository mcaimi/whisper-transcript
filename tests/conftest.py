import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from whisper_transcript.api.app import create_app
from whisper_transcript.api.services import Services
from whisper_transcript.core import config as config_module
from whisper_transcript.core.config import AppConfig, Backend
from whisper_transcript.core.engines.faster_whisper_engine import FasterWhisperEngine
from whisper_transcript.core.engines.transformers_engine import TransformersEngine


def make_wav(seconds: float, sample_rate: int = 44_100, channels: int = 2) -> bytes:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    frames = np.repeat(tone[:, None], channels, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(frames.tobytes())
    return buf.getvalue()


class FakePipeline:
    """Mimics the transformers ASR pipeline: one segment per 10 s of input."""

    def __init__(self):
        self.calls = []

    def __call__(self, inputs, return_timestamps=False, return_language=False, generate_kwargs=None):
        self.calls.append(generate_kwargs)
        length = len(inputs["raw"]) / inputs["sampling_rate"]
        chunks = []
        start = 0.0
        while start < length:
            end = min(start + 10.0, length)
            chunk = {"timestamp": (start, None if end == length else end), "text": f" w{start:g}"}
            if return_language:
                chunk["language"] = "italian"
            chunks.append(chunk)
            start += 10.0
        return {"text": "".join(c["text"] for c in chunks), "chunks": chunks}


class FakeWhisperModel:
    """Mimics faster_whisper.WhisperModel: lazily yields one segment per 10 s."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language=None, task="transcribe", beam_size=5, vad_filter=False):
        self.calls.append(
            {"language": language, "task": task, "beam_size": beam_size, "vad_filter": vad_filter}
        )
        length = len(audio) / 16_000

        def generate():
            start = 0.0
            while start < length:
                end = min(start + 10.0, length)
                yield SimpleNamespace(start=start, end=end, text=f" f{start:g}")
                start += 10.0

        info = SimpleNamespace(
            language=language or "it",
            language_probability=1.0 if language else 0.93,
            duration=length,
        )
        return generate(), info


@pytest.fixture
def all_backends(monkeypatch):
    """Pretend every backend is installed."""
    monkeypatch.setattr(config_module, "backend_installed", lambda backend: True)


@pytest.fixture
def config(tmp_path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "whisper": {
                "model": "Whisper Tiny",
                "supported_models": {
                    "Whisper Tiny": "openai/whisper-tiny",
                    "Faster Whisper Tiny": {
                        "repo": "Systran/faster-whisper-tiny",
                        "backend": "faster-whisper",
                    },
                },
            },
            "huggingface": {"local_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "hf")},
            "server": {"upload_dir": str(tmp_path / "uploads"), "max_upload_mb": 5},
        }
    )


@pytest.fixture
def fake_pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def fake_whisper_model() -> FakeWhisperModel:
    return FakeWhisperModel()


@pytest.fixture
def client(config, fake_pipeline, fake_whisper_model, all_backends, monkeypatch):
    services = Services.create(config)

    def get_engine(spec, low_vram=True):
        if spec.backend == Backend.FASTER_WHISPER:
            return FasterWhisperEngine(fake_whisper_model)
        return TransformersEngine(fake_pipeline)

    monkeypatch.setattr(services.models, "get_engine", get_engine)
    with TestClient(create_app(config, services)) as c:
        yield c
