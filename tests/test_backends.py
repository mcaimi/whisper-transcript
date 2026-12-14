import numpy as np
import pytest

from tests.conftest import FakeWhisperModel
from whisper_transcript.core import config as config_module
from whisper_transcript.core.config import AppConfig, Backend
from whisper_transcript.core.engines import Capability
from whisper_transcript.core.engines.faster_whisper_engine import FasterWhisperEngine
from whisper_transcript.core.languages import to_code, to_name
from whisper_transcript.core.models import ModelManager
from whisper_transcript.core.transcribe import DecodeOptions, TranscriptionCancelled

SR = 16_000

MIXED = {
    "whisper": {
        "model": "Faster Small",
        "supported_models": {
            "Whisper Tiny": "openai/whisper-tiny",
            "Faster Small": {
                "repo": "Systran/faster-whisper-small",
                "backend": "faster-whisper",
                "compute_type": "int8_float32",
            },
        },
    }
}


def test_config_accepts_plain_and_mapping_entries(all_backends):
    cfg = AppConfig.model_validate(MIXED).whisper
    tiny, small = cfg.models
    assert (tiny.id, tiny.backend, tiny.repo_id) == ("whisper-tiny", Backend.TRANSFORMERS, "openai/whisper-tiny")
    assert (small.id, small.backend, small.compute_type) == ("faster-small", Backend.FASTER_WHISPER, "int8_float32")
    assert cfg.default_model_id == "faster-small"


def test_config_hides_models_without_backend(monkeypatch):
    monkeypatch.setattr(config_module, "backend_installed", lambda b: b == Backend.TRANSFORMERS)
    cfg = AppConfig.model_validate(MIXED).whisper
    assert [m.id for m in cfg.models] == ["whisper-tiny"]
    assert len(cfg.all_models) == 2
    # the configured default is unavailable: fall back to the first listed model
    assert cfg.default_model_id == "whisper-tiny"
    assert cfg.get_model("faster-small") is None


def test_bundled_parameters_file_parses(all_backends):
    cfg = config_module.load_config(config_module.DEFAULT_CONFIG_FILE)
    backends = {m.backend for m in cfg.whisper.models}
    assert backends == {Backend.TRANSFORMERS, Backend.FASTER_WHISPER}


@pytest.mark.parametrize(
    "value,expected",
    [("English", "en"), ("italian", "it"), ("en", "en"), (" DE ", "de"), ("Castilian", "es"), ("auto", None), (None, None), ("", None)],
)
def test_language_codes(value, expected):
    assert to_code(value) == expected


def test_language_unknown():
    with pytest.raises(ValueError):
        to_code("Klingon")
    assert to_name("it") == "Italian"


def test_faster_whisper_runtime_and_capabilities(all_backends, monkeypatch):
    from whisper_transcript.core.engines import faster_whisper_engine

    cfg = AppConfig.model_validate(MIXED)
    manager = ModelManager(cfg)
    small = cfg.whisper.get_model("faster-small")
    tiny = cfg.whisper.get_model("whisper-tiny")

    monkeypatch.setattr(faster_whisper_engine, "_cuda_available", lambda: False)
    assert manager.runtime(small).device == "cpu"
    assert manager.runtime(small).precision == "int8_float32"  # explicit override
    monkeypatch.setattr(faster_whisper_engine, "_cuda_available", lambda: True)
    small_auto = small.model_copy(update={"compute_type": None})
    assert manager.runtime(small_auto, low_vram=True).precision == "int8_float16"
    assert manager.runtime(small_auto, low_vram=False).precision == "float16"

    assert Capability.VAD in manager.capabilities(small)
    assert Capability.VAD not in manager.capabilities(tiny)


def test_faster_whisper_engine_transcribes():
    model = FakeWhisperModel()
    progress = []
    result = FasterWhisperEngine(model).transcribe(
        np.zeros(SR * 25, dtype=np.float32),
        DecodeOptions(language=None, task="translate", beam_size=None, vad_filter=True),
        on_progress=lambda d, t: progress.append((d, t)),
    )
    assert model.calls == [{"language": None, "task": "translate", "beam_size": 5, "vad_filter": True}]
    assert [(s.start, s.end) for s in result.segments] == [(0, 10), (10, 20), (20, 25)]
    assert result.text == "f0 f10 f20"
    assert result.detected_language == "it"
    assert result.language_probability == pytest.approx(0.93)
    assert progress[0] == (0.0, 25.0) and progress[-1] == (25.0, 25.0)


def test_faster_whisper_engine_cancels_between_segments():
    calls = iter([False, True])
    with pytest.raises(TranscriptionCancelled):
        FasterWhisperEngine(FakeWhisperModel()).transcribe(
            np.zeros(SR * 25, dtype=np.float32),
            DecodeOptions(),
            should_cancel=lambda: next(calls, True),
        )
