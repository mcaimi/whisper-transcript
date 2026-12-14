"""Application configuration.

Settings are read from a YAML file (``parameters.yaml`` by default) and can be
overridden by environment variables or a ``.env`` file in the working directory:

* ``CONFIG_FILE`` - path to an alternative YAML configuration file
* ``HF_TOKEN``    - HuggingFace access token (takes precedence over the YAML value)
"""

from __future__ import annotations

import importlib.util
import re
from enum import Enum
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PACKAGE_DIR / "parameters.yaml"

# placeholder tokens shipped in sample configs are treated as "no token"
_PLACEHOLDER_TOKENS = {"", "your_api_token", "changeme"}


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


class Backend(str, Enum):
    TRANSFORMERS = "transformers"
    FASTER_WHISPER = "faster-whisper"


# python module required by each backend
_BACKEND_MODULES = {
    Backend.TRANSFORMERS: "transformers",
    Backend.FASTER_WHISPER: "faster_whisper",
}


def backend_installed(backend: Backend) -> bool:
    return importlib.util.find_spec(_BACKEND_MODULES[backend]) is not None


def installed_backends() -> list[Backend]:
    return [b for b in Backend if backend_installed(b)]


class ModelEntry(BaseModel):
    """A model declared in ``whisper.supported_models``."""

    repo: str
    backend: Backend = Backend.TRANSFORMERS
    # CTranslate2 compute type (faster-whisper only); chosen automatically if unset
    compute_type: str | None = None


class ModelSpec(BaseModel):
    id: str
    name: str
    repo_id: str
    backend: Backend = Backend.TRANSFORMERS
    compute_type: str | None = None


class WhisperConfig(BaseModel):
    model: str = "Whisper Tiny"
    # display name -> HuggingFace repo id, or a ModelEntry mapping
    supported_models: dict[str, str | ModelEntry] = Field(
        default_factory=lambda: {"Whisper Tiny": "openai/whisper-tiny"}
    )
    revision: str = "main"

    @model_validator(mode="after")
    def _validate_models(self) -> "WhisperConfig":
        if not self.supported_models:
            raise ValueError("whisper.supported_models must not be empty")
        if self.model not in self.supported_models:
            raise ValueError(
                f"whisper.model '{self.model}' is not listed in whisper.supported_models"
            )
        return self

    @property
    def all_models(self) -> list[ModelSpec]:
        specs = []
        for name, entry in self.supported_models.items():
            if isinstance(entry, str):
                entry = ModelEntry(repo=entry)
            specs.append(
                ModelSpec(
                    id=slugify(name),
                    name=name,
                    repo_id=entry.repo,
                    backend=entry.backend,
                    compute_type=entry.compute_type,
                )
            )
        return specs

    @property
    def models(self) -> list[ModelSpec]:
        """Models whose backend is installed."""
        return [m for m in self.all_models if backend_installed(m.backend)]

    @property
    def default_model_id(self) -> str:
        available = self.models
        preferred = slugify(self.model)
        if any(m.id == preferred for m in available):
            return preferred
        return available[0].id if available else preferred

    def get_model(self, model_id: str) -> ModelSpec | None:
        return next((m for m in self.models if m.id == model_id), None)


class FasterWhisperConfig(BaseModel):
    # CPU threads used by CTranslate2 (0 = library default)
    cpu_threads: int = 0
    # parallel workers per model; >1 only helps with concurrent requests
    num_workers: int = 1


class HuggingFaceConfig(BaseModel):
    apitoken: str | None = None
    local_dir: Path = Path("/tmp/cache/huggingface/local_repo")
    cache_dir: Path = Path("/tmp/cache/huggingface")

    @field_validator("apitoken")
    @classmethod
    def _drop_placeholder(cls, v: str | None) -> str | None:
        if v is None or v.strip() in _PLACEHOLDER_TOKENS:
            return None
        return v


class FeaturesConfig(BaseModel):
    supported_audio_formats: list[str] = ["mp3", "wav"]
    supported_video_formats: list[str] = ["mp4"]
    languages: list[str] = ["English", "German", "French", "Italian", "Spanish"]

    @property
    def supported_formats(self) -> list[str]:
        return [f.lower() for f in self.supported_audio_formats + self.supported_video_formats]


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    max_upload_mb: int = 500
    media_ttl_minutes: int = 120
    upload_dir: Path | None = None
    cors_origins: list[str] = []


class AppConfig(BaseModel):
    whisper: WhisperConfig = WhisperConfig()
    faster_whisper: FasterWhisperConfig = FasterWhisperConfig()
    huggingface: HuggingFaceConfig = HuggingFaceConfig()
    features: FeaturesConfig = FeaturesConfig()
    server: ServerConfig = ServerConfig()


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    config_file: Path = DEFAULT_CONFIG_FILE
    hf_token: str | None = None


def load_config(config_file: Path | str | None = None) -> AppConfig:
    env = EnvSettings()
    path = Path(config_file) if config_file else env.config_file
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    cfg = AppConfig.model_validate(data)
    if env.hf_token:
        cfg.huggingface.apitoken = env.hf_token
    return cfg


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()
