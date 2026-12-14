"""Signal visualisation helpers: waveform peaks and spectrogram images."""

from __future__ import annotations

import io
import math
from typing import Literal

import numpy as np
import torch
import torchaudio.transforms as T
from matplotlib import image as mpimg

from .audio import INFERENCE_SAMPLE_RATE

FFT_SIZE = 512
MEL_FFT_SIZE = 1024
NUM_MELS = 128
MAX_SPECTROGRAM_COLUMNS = 1200

SpectrogramKind = Literal["power", "mel"]


def waveform_peaks(samples: np.ndarray, points: int = 1000) -> tuple[list[float], list[float]]:
    """Downsample a signal to ``points`` (min, max) pairs for drawing."""
    n = samples.shape[-1]
    if n == 0:
        return [], []
    points = max(1, min(points, n))
    edges = np.linspace(0, n, points + 1, dtype=np.int64)
    mins = np.minimum.reduceat(samples, edges[:-1])
    maxs = np.maximum.reduceat(samples, edges[:-1])
    return mins.round(4).tolist(), maxs.round(4).tolist()


def spectrogram_png(
    samples: np.ndarray,
    kind: SpectrogramKind = "power",
    sample_rate: int = INFERENCE_SAMPLE_RATE,
    cmap: str = "magma",
) -> bytes:
    """Render a dB-scaled spectrogram as a bare PNG (no axes).

    Rows are frequency bins (low frequencies at the bottom), columns are time.
    The hop length grows with the clip duration so long files stay cheap.
    """
    n_fft = MEL_FFT_SIZE if kind == "mel" else FFT_SIZE
    signal = torch.tensor(np.asarray(samples, dtype=np.float32))
    if signal.numel() < n_fft:
        signal = torch.nn.functional.pad(signal, (0, n_fft - signal.numel()))

    hop = max(n_fft // 2, math.ceil(signal.numel() / MAX_SPECTROGRAM_COLUMNS))
    spec = T.Spectrogram(n_fft=n_fft, hop_length=hop, power=2)(signal)
    if kind == "mel":
        spec = T.MelScale(n_mels=NUM_MELS, sample_rate=sample_rate, n_stft=n_fft // 2 + 1)(spec)
    db = T.AmplitudeToDB(top_db=80)(spec).numpy()

    buf = io.BytesIO()
    mpimg.imsave(buf, db, cmap=cmap, origin="lower", format="png")
    return buf.getvalue()
