from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Iterator, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


Handler = Callable[[Dict[str, Any]], Dict[str, Any]]


class JobQueue:
    """A minimal FIFO job queue."""

    def __init__(self, handler: Optional[Handler] = None) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler: Optional[Handler] = handler

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.COMPLETED:
            return None
        return job.result

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_next(self) -> Optional[str]:
        """Process the next pending job; returns its job_id or None if empty."""
        if not self._pending:
            return None

        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job.status = JobStatus.RUNNING

        try:
            if self._handler is not None:
                job.result = self._handler(job.data)
            else:
                job.result = {
                    "job_id": job.job_id,
                    "status": JobStatus.COMPLETED.value,
                    "data": job.data,
                }
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.status = JobStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"

        return job_id

    def process_all(self) -> int:
        """Process every pending job; returns the number processed."""
        count = 0
        while self._pending:
            self.process_next()
            count += 1
        return count

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def is_pending(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        return job is not None and job.status in (JobStatus.PENDING, JobStatus.RUNNING)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __iter__(self) -> Iterator[Job]:
        for job_id in self._pending:
            yield self._jobs[job_id]

    def __repr__(self) -> str:
        return f"JobQueue(total={len(self._jobs)}, pending={len(self._pending)})"