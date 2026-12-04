"""A small, composable job queue: Job + RetryPolicy + JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class Job:
    """A unit of work handed to the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy: no sleeping, just bounded retries."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Run ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue (FIFO within a priority) of :class:`Job` objects."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._pending: list[tuple[int, int, str]] = []  # (-priority, seq, job_id)
        self._queued: set[str] = set()
        self._sequence = 0

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        existing = self._jobs.get(job_id)
        if existing is not None:
            existing.data = data if data is not None else {}
            existing.priority = int(priority)
            return

        job = Job(id=job_id, data=data if data is not None else {}, priority=int(priority))
        self._jobs[job_id] = job
        self._queued.add(job_id)
        heapq.heappush(self._pending, (-job.priority, self._sequence, job_id))
        self._sequence += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Execute ``processor`` for a job, delegating retries to the policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        self._queued.discard(job_id)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        """Highest priority job first; FIFO among equal priorities."""
        while self._pending:
            _neg_priority, _seq, job_id = heapq.heappop(self._pending)
            if job_id not in self._queued:
                continue
            self._queued.discard(job_id)
            job = self._jobs[job_id]
            return job.id, job.data
        return None

    # ------------------------------------------------------------- helpers

    def get_job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def __len__(self) -> int:
        return len(self._queued)

    @property
    def jobs(self) -> dict[str, Job]:
        return dict(self._jobs)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(pending={len(self._queued)}, jobs={len(self._jobs)})"


__all__ = ["Job", "RetryPolicy", "JobQueue"]