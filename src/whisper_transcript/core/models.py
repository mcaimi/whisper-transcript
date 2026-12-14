"""Whisper model download and lifecycle management."""

from __future__ import annotations

import logging
import threading
from enum import Enum
from pathlib import Path
import huggingface_hub as hf

from .config import AppConfig, Backend, ModelSpec
from .device import Accelerator, detect_accelerator
from .engines import Capability, Engine, Runtime

log = logging.getLogger(__name__)


class ModelStatus(str, Enum):
    AVAILABLE = "available"
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


class ModelManager:
    """Downloads checkpoints and keeps a single inference engine in memory.

    Only one model is resident at a time: requesting a different model (or a
    different memory setting) releases the current one first.
    """

    def __init__(self, config: AppConfig, accelerator: Accelerator | None = None):
        self.config = config
        self.accelerator = accelerator or detect_accelerator()
        self._lock = threading.RLock()
        self._engine: Engine | None = None
        self._loaded_key: tuple[str, bool] | None = None
        self._busy: dict[str, ModelStatus] = {}
        self._errors: dict[str, str] = {}

    # -- paths & status -------------------------------------------------

    def local_path(self, spec: ModelSpec) -> Path:
        return Path(self.config.huggingface.local_dir) / spec.repo_id

    def is_downloaded(self, spec: ModelSpec) -> bool:
        return (self.local_path(spec) / "config.json").is_file()

    def status(self, spec: ModelSpec) -> ModelStatus:
        if spec.id in self._busy:
            return self._busy[spec.id]
        if self._loaded_key and self._loaded_key[0] == spec.id:
            return ModelStatus.LOADED
        if spec.id in self._errors:
            return ModelStatus.ERROR
        if self.is_downloaded(spec):
            return ModelStatus.DOWNLOADED
        return ModelStatus.AVAILABLE

    def error(self, spec: ModelSpec) -> str | None:
        return self._errors.get(spec.id)

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded_key[0] if self._loaded_key else None

    # -- operations -----------------------------------------------------

    def download(self, spec: ModelSpec) -> Path:
        hf_cfg = self.config.huggingface
        target = self.local_path(spec)
        target.mkdir(parents=True, exist_ok=True)
        Path(hf_cfg.cache_dir).mkdir(parents=True, exist_ok=True)

        self._busy[spec.id] = ModelStatus.DOWNLOADING
        try:
            log.info("Downloading %s to %s", spec.repo_id, target)
            path = hf.snapshot_download(
                repo_id=spec.repo_id,
                revision=self.config.whisper.revision,
                token=hf_cfg.apitoken,
                cache_dir=str(hf_cfg.cache_dir),
                local_dir=str(target),
            )
            self._errors.pop(spec.id, None)
            return Path(path)
        except Exception as e:
            self._errors[spec.id] = f"download failed: {e}"
            raise
        finally:
            self._busy.pop(spec.id, None)

    def runtime(self, spec: ModelSpec, low_vram: bool = True) -> Runtime:
        """Device and precision the model runs with (without loading it)."""
        if spec.backend == Backend.FASTER_WHISPER:
            from .engines import faster_whisper_engine

            return faster_whisper_engine.runtime(spec.compute_type, low_vram)
        from .engines import transformers_engine

        return transformers_engine.runtime(self.accelerator)

    @staticmethod
    def capabilities(spec: ModelSpec) -> frozenset[Capability]:
        if spec.backend == Backend.FASTER_WHISPER:
            from .engines import faster_whisper_engine

            return faster_whisper_engine.CAPABILITIES
        from .engines import transformers_engine

        return transformers_engine.CAPABILITIES

    def get_engine(self, spec: ModelSpec, low_vram: bool = True) -> Engine:
        """Return a ready engine, downloading and loading the model as needed."""
        key = (spec.id, low_vram)
        with self._lock:
            if self._loaded_key == key and self._engine is not None:
                return self._engine

            self.unload()
            path = self.local_path(spec) if self.is_downloaded(spec) else self.download(spec)

            self._busy[spec.id] = ModelStatus.LOADING
            try:
                self._engine = self._build_engine(spec, path, low_vram)
                self._loaded_key = key
                self._errors.pop(spec.id, None)
            except Exception as e:
                self._errors[spec.id] = f"load failed: {e}"
                raise
            finally:
                self._busy.pop(spec.id, None)
            return self._engine

    def unload(self) -> None:
        with self._lock:
            if self._engine is None:
                return
            self._engine = None
            self._loaded_key = None
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def _build_engine(self, spec: ModelSpec, path: Path, low_vram: bool) -> Engine:
        if spec.backend == Backend.FASTER_WHISPER:
            from .engines.faster_whisper_engine import FasterWhisperEngine

            rt = self.runtime(spec, low_vram)
            log.info("Loading %s with faster-whisper on %s/%s", spec.repo_id, rt.device, rt.precision)
            return FasterWhisperEngine.load(path, rt, self.config.faster_whisper)

        from .engines.transformers_engine import TransformersEngine

        log.info("Loading %s with transformers on %s", spec.repo_id, self.accelerator.device)
        return TransformersEngine.load(path, self.accelerator, low_vram)
