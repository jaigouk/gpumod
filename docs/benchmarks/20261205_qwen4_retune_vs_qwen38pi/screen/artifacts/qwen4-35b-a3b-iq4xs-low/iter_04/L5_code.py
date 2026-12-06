"""A small composable job queue with retry support.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Executes a callable, retrying on failure with a bounded number of attempts.

    No sleeping is performed; attempts are counted only.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, max_attempts)

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        last_error: Exception | None = None

        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception as exc:  # noqa: BLE001 - retry on any failure
                last_error = exc

        raise_last = last_error is not None
        del raise_last
        return False, attempts


class JobQueue:
    """Holds jobs ordered by priority and processes them with a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: list[Job] = []
        self._sequence: int = 0

    # -- mutation ---------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Append a job. Duplicate ids are rejected silently."""
        if any(job.id == job_id for job in self._jobs):
            return
        self._sequence += 1
        self._jobs.append(
            Job(id=job_id, data=data, priority=priority, retries=0)
        )

    def remove_job(self, job_id: str) -> bool:
        """Drop a job from the queue. Returns True if it was present."""
        for index, job in enumerate(self._jobs):
            if job.id == job_id:
                del self._jobs[index]
                return True
        return False

    # -- access -----------------------------------------------------------
    def _select_next(self) -> Job | None:
        """Highest priority first; FIFO among equal priorities."""
        best: Job | None = None
        best_key: tuple[int, int] | None = None

        for index, job in enumerate(self._jobs):
            key = (-job.priority, index)
            if best_key is None or key < best_key:
                best_key = key
                best = job
        return best

    def get_next_job(self) -> tuple[str, dict] | None:
        """Peek at the next job as ``(id, data)`` without removing it."""
        job = self._select_next()
        if job is None:
            return None
        return job.id, job.data

    def __len__(self) -> int:
        return len(self._jobs)

    # -- processing -------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(data)`` for the given job under the retry policy."""
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        if success:
            self.remove_job(job_id)
        return success