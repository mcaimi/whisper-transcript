"""Temporary storage for uploaded media."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from whisper_transcript.core import audio

_COPY_BUFFER = 1024 * 1024


class UploadTooLarge(Exception):
    pass


@dataclass
class MediaItem:
    id: str
    filename: str
    created_at: float
    metadata: audio.MediaMetadata
    directory: Path

    @property
    def source_path(self) -> Path:
        return self.directory / "source"

    @property
    def samples_path(self) -> Path:
        return self.directory / "samples.npy"

    @property
    def preview_path(self) -> Path:
        return self.directory / "preview.wav"

    def load_samples(self) -> np.ndarray:
        return np.load(self.samples_path, mmap_mode="r")

    def ensure_preview(self) -> Path:
        """Write the 16 kHz mono WAV rendition on first use."""
        if not self.preview_path.is_file():
            tmp = self.preview_path.with_suffix(".tmp")
            tmp.write_bytes(audio.to_wav_bytes(self.load_samples()))
            tmp.replace(self.preview_path)
        return self.preview_path


class MediaStore:
    """Keeps uploads on disk alongside their 16 kHz mono decoding.

    Items expire ``ttl_seconds`` after upload.
    """

    def __init__(self, root: Path | None, ttl_seconds: int, max_bytes: int):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="whisper-media-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.max_bytes = max_bytes
        self._items: dict[str, MediaItem] = {}
        self._lock = threading.Lock()

    def add(self, filename: str, stream: BinaryIO) -> MediaItem:
        media_id = uuid.uuid4().hex
        directory = self.root / media_id
        directory.mkdir()
        try:
            source = directory / "source"
            written = 0
            with open(source, "wb") as out:
                while block := stream.read(_COPY_BUFFER):
                    written += len(block)
                    if written > self.max_bytes:
                        raise UploadTooLarge()
                    out.write(block)

            metadata = audio.probe(source)
            samples = audio.load_for_inference(source)
            np.save(directory / "samples.npy", samples)
            (directory / "info.json").write_text(
                json.dumps({"filename": filename, "metadata": asdict(metadata)})
            )
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

        item = MediaItem(media_id, filename, time.time(), metadata, directory)
        with self._lock:
            self._items[media_id] = item
        self.purge_expired()
        return item

    def get(self, media_id: str) -> MediaItem | None:
        with self._lock:
            return self._items.get(media_id)

    def delete(self, media_id: str) -> bool:
        with self._lock:
            item = self._items.pop(media_id, None)
        if item:
            shutil.rmtree(item.directory, ignore_errors=True)
        return item is not None

    def purge_expired(self) -> None:
        cutoff = time.time() - self.ttl_seconds
        with self._lock:
            expired = [i for i in self._items.values() if i.created_at < cutoff]
        for item in expired:
            self.delete(item.id)

    def close(self) -> None:
        with self._lock:
            ids = list(self._items)
        for media_id in ids:
            self.delete(media_id)
