"""Background transcription jobs.

Jobs run one at a time on a dedicated worker thread, since the model shares a
single accelerator.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from whisper_transcript.core.transcribe import TranscriptionCancelled, TranscriptionResult

log = logging.getLogger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    LOADING_MODEL = "loading_model"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)


@dataclass
class Job:
    id: str
    media_id: str
    filename: str
    params: dict
    created_at: float = field(default_factory=time.time)
    status: JobStatus = JobStatus.QUEUED
    processed_seconds: float = 0.0
    duration: float = 0.0
    error: str | None = None
    result: TranscriptionResult | None = None
    started_at: float | None = None
    finished_at: float | None = None
    version: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: Future | None = None

    @property
    def progress(self) -> float:
        if self.status == JobStatus.COMPLETED:
            return 1.0
        if not self.duration:
            return 0.0
        return min(1.0, self.processed_seconds / self.duration)

    def touch(self, **changes) -> None:
        for k, v in changes.items():
            setattr(self, k, v)
        self.version += 1


class JobContext:
    """Handle given to a running job for status reporting and cancellation."""

    def __init__(self, job: Job):
        self._job = job

    def set_status(self, status: JobStatus) -> None:
        self._job.touch(status=status)

    def progress(self, processed_seconds: float, duration: float) -> None:
        self._job.touch(
            status=JobStatus.RUNNING, processed_seconds=processed_seconds, duration=duration
        )

    def cancelled(self) -> bool:
        return self._job.cancel_event.is_set()


JobFn = Callable[[JobContext], TranscriptionResult]


class JobManager:
    def __init__(self, max_finished: int = 100):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max_finished = max_finished

    def submit(self, media_id: str, filename: str, params: dict, fn: JobFn) -> Job:
        job = Job(id=uuid.uuid4().hex, media_id=media_id, filename=filename, params=params)
        with self._lock:
            self._jobs[job.id] = job
        self._prune()
        job.future = self._executor.submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn: JobFn) -> None:
        if job.cancel_event.is_set():
            job.touch(status=JobStatus.CANCELLED, finished_at=time.time())
            return
        job.touch(started_at=time.time())
        try:
            result = fn(JobContext(job))
            job.touch(status=JobStatus.COMPLETED, result=result, finished_at=time.time())
        except TranscriptionCancelled:
            job.touch(status=JobStatus.CANCELLED, finished_at=time.time())
        except Exception as e:
            log.exception("Job %s failed", job.id)
            job.touch(status=JobStatus.FAILED, error=str(e), finished_at=time.time())

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job and not job.status.finished:
            job.cancel_event.set()
            job.version += 1
        return job

    def run_exclusive(self, fn: Callable[[], object]) -> Future:
        """Run arbitrary work (e.g. model loading) on the inference thread."""
        return self._executor.submit(fn)

    def _prune(self) -> None:
        with self._lock:
            finished = [j for j in self._jobs.values() if j.status.finished]
            finished.sort(key=lambda j: j.created_at)
            for job in finished[: max(0, len(finished) - self._max_finished)]:
                del self._jobs[job.id]

    def shutdown(self) -> None:
        for job in self.list():
            job.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
