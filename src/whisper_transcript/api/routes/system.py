from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from fastapi import APIRouter, Depends, status

from whisper_transcript.api.schemas import AppInfo, DeviceInfo, ErrorResponse, Health, ModelInfo
from whisper_transcript.api.services import Services, get_services
from whisper_transcript.core.config import Backend, ModelSpec, installed_backends
from whisper_transcript.core.engines import faster_whisper_engine, transformers_engine

router = APIRouter(tags=["system"])

try:
    APP_VERSION = version("whisper-transcript")
except PackageNotFoundError:  # running from a source checkout
    APP_VERSION = "dev"


_DEFAULT_BEAM = {
    Backend.TRANSFORMERS: transformers_engine.DEFAULT_BEAM_SIZE,
    Backend.FASTER_WHISPER: faster_whisper_engine.DEFAULT_BEAM_SIZE,
}


def _model_info(services: Services, spec: ModelSpec, low_vram: bool) -> ModelInfo:
    rt = services.models.runtime(spec, low_vram)
    return ModelInfo(
        id=spec.id,
        name=spec.name,
        repo_id=spec.repo_id,
        backend=spec.backend,
        device=rt.device,
        precision=rt.precision,
        capabilities=sorted(services.models.capabilities(spec), key=lambda c: c.value),
        default_beam_size=_DEFAULT_BEAM[spec.backend],
        status=services.models.status(spec),
        error=services.models.error(spec),
    )


@router.get("/health", response_model=Health)
def health() -> Health:
    return Health(version=APP_VERSION)


@router.get("/info", response_model=AppInfo, summary="Server capabilities and defaults")
def info(low_vram: bool = True, services: Services = Depends(get_services)) -> AppInfo:
    cfg = services.config
    acc = services.models.accelerator
    return AppInfo(
        version=APP_VERSION,
        device=DeviceInfo(device=acc.device, dtype=acc.dtype_name),
        backends=installed_backends(),
        default_model=cfg.whisper.default_model_id,
        models=[_model_info(services, m, low_vram) for m in cfg.whisper.models],
        languages=cfg.features.languages,
        tasks=["transcribe", "translate"],
        accepted_formats=cfg.features.supported_formats,
        max_upload_mb=cfg.server.max_upload_mb,
    )


@router.get("/models", response_model=list[ModelInfo], tags=["models"])
def list_models(
    low_vram: bool = True, services: Services = Depends(get_services)
) -> list[ModelInfo]:
    return [_model_info(services, m, low_vram) for m in services.config.whisper.models]


@router.post(
    "/models/{model_id}/load",
    response_model=ModelInfo,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["models"],
    summary="Download and load a model in the background",
    responses={404: {"model": ErrorResponse}},
)
def load_model(
    model_id: str, low_vram: bool = True, services: Services = Depends(get_services)
) -> ModelInfo:
    spec = services.resolve_model(model_id)
    services.jobs.run_exclusive(lambda: services.models.get_engine(spec, low_vram=low_vram))
    return _model_info(services, spec, low_vram)
