from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable with (nominal) backoff until success or exhaustion."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts

    @property
    def max_retries(self) -> int:
        """Number of retries allowed in addition to the first attempt."""
        return self.max_attempts - 1

    def backoff(self, attempt: int) -> float:
        """Exponential backoff in seconds for the given 1-based attempt."""
        return float(2 ** max(attempt - 1, 0))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """
        Call fn(data), retrying on any exception until it succeeds or
        max_attempts has been reached. Does not actually sleep.

        Returns (success, attempts_made).
        """
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
            except Exception:
                self._pause(attempt)
                continue
            return True, attempts_made
        return False, attempts_made

    def _pause(self, attempt: int) -> None:
        """Hook for backoff; intentionally a no-op so tests stay fast."""
        _ = self.backoff(attempt)


class JobQueue:
    """Priority job queue (FIFO within a priority) that composes RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._waiting: Deque[str] = deque()
        self._completed: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise KeyError(f"job already exists: {job_id}")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._waiting.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job: {job_id}")
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)
        if success:
            self._remove_pending(job_id)
            self._completed.append(job_id)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        self._waiting = deque(j for j in self._waiting if j in self._jobs)
        if not self._waiting:
            return None
        best_index = min(
            range(len(self._waiting)),
            key=lambda i: (-self._jobs[self._waiting[i]].priority, i),
        )
        job_id = self._waiting[best_index]
        job = self._jobs[job_id]
        return job.id, job.data

    def complete_job(self, job_id: str) -> bool:
        job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        self._remove_pending(job_id)
        self._completed.append(job_id)
        return True

    def mark_failed(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def pending_count(self) -> int:
        self._waiting = deque(j for j in self._waiting if j in self._jobs)
        return len(self._waiting)

    @property
    def completed_ids(self) -> list[str]:
        return list(self._completed)

    def _remove_pending(self, job_id: str) -> None:
        self._waiting = deque(j for j in self._waiting if j != job_id)