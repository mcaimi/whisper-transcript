"""Compute device detection."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Accelerator:
    device: str
    dtype: torch.dtype

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).removeprefix("torch.")


def detect_accelerator() -> Accelerator:
    if torch.cuda.is_available():
        return Accelerator("cuda", torch.float16)
    if torch.backends.mps.is_available():
        return Accelerator("mps", torch.float32)
    return Accelerator("cpu", torch.float32)
