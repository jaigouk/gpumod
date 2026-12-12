from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = "pending"  # pending | running | completed | failed
    result: Optional[dict] = None
    error: Optional[str] = None


class JobQueue:
    """Minimal FIFO job queue with per-job result storage."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._handler = handler
        self._counter = itertools.count(1)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Enqueue a job at the back of the queue and return its job_id."""
        if job_id is None:
            job_id = f"job-{next(self._counter)}"
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        self._jobs[job_id] = Job(job_id=job_id, data=dict(data or {}))
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, else None."""
        job = self._jobs.get(job_id)
        if job is None or job.status != "completed":
            return None
        return job.result

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_next(self) -> Optional[str]:
        """Process the oldest pending job; return its job_id, or None if empty."""
        if not self._pending:
            return None

        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job.status = "running"

        try:
            job.result = self._handler(job.data) if self._handler else dict(job.data)
            job.status = "completed"
        except Exception as exc:  # noqa: BLE001
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"

        return job_id

    def process_all(self) -> list[str]:
        """Process every pending job in FIFO order."""
        processed = []
        while self._pending:
            processed.append(self.process_next())
        return processed

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def peek(self) -> Optional[str]:
        """job_id of the next job to be processed, without processing it."""
        return self._pending[0] if self._pending else None

    def status(self, job_id: str) -> Optional[str]:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def is_empty(self) -> bool:
        return not self._pending

    def __len__(self) -> int:
        return len(self._jobs)

    def __repr__(self) -> str:
        return f"<JobQueue total={len(self._jobs)} pending={len(self._pending)}>"