"""A basic in-memory FIFO job queue."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Dict, Iterator, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None


Handler = Callable[[dict], Optional[dict]]


class JobQueue:
    """FIFO queue that stores jobs until they are processed."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._lock = threading.Lock()
        self._counter = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Enqueue a job and return its job_id."""
        if job_id is None:
            job_id = self._auto_id()
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"job_id {job_id!r} already exists")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data or {}))
            self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not completed/unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def complete_job(self, job_id: str, result: Optional[dict] = None) -> None:
        """Mark a job completed with the given result."""
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.COMPLETED
            job.result = dict(result or {})

    def fail_job(self, job_id: str, error: str = "") -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.FAILED
            job.error = error

    def run_next(self, handler: Handler) -> Optional[str]:
        """Process the oldest pending job with `handler`; return its job_id."""
        job_id = self._pop()
        if job_id is None:
            return None
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.RUNNING
        try:
            result = handler(job.data)
        except Exception as exc:  # pragma: no cover - depends on handler
            self.fail_job(job_id, repr(exc))
        else:
            self.complete_job(job_id, result if isinstance(result, dict) else {"result": result})
        return job_id

    def run_all(self, handler: Handler) -> int:
        """Process all pending jobs in FIFO order; return how many were run."""
        count = 0
        while self.run_next(handler) is not None:
            count += 1
        return count

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._jobs))

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _pop(self) -> Optional[str]:
        with self._lock:
            return self._pending.popleft() if self._pending else None

    def _auto_id(self) -> str:
        self._counter += 1
        return f"job-{self._counter}"