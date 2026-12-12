from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None


def default_handler(data: dict) -> dict:
    """Trivial handler: echo the job payload back as its result."""
    return {"echo": dict(data)}


class JobQueue:
    """Minimal in-memory FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler: Callable[[dict], dict] = handler or default_handler
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Enqueue a job and return its job_id."""
        data = data or {}
        if job_id is None:
            job_id = uuid.uuid4().hex

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
        return job_id

    # ----------------------------------------------------------- process

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; returns its result or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job = self._jobs[self._pending.popleft()]
            job.status = JobStatus.PROCESSING

        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            job.status = JobStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            return None

        job.status = JobStatus.COMPLETED
        job.result = result
        return result

    def process_all(self) -> None:
        with self._lock:
            while self._pending:
                self.process_next()

    # ----------------------------------------------------------- results

    def get_result(self, job_id: str) -> Optional[dict]:
        """Result of a completed job, or None if missing/incomplete."""
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.COMPLETED:
            return None
        return job.result

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        job = self._jobs.get(job_id)
        return job.error if job else None

    # ------------------------------------------------------------- state

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs