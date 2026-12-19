"""Composable job queue with retry-with-backoff."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    """A unit of work queued for processing."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics around an arbitrary callable."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call fn(data), retrying on any exception until success or max_attempts.

        Returns (success, attempts_made). No sleeping occurs.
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
    """Orchestrates Jobs using an injected RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=dict(data), priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                job.retries += 1
                success, _attempts = self.policy.run(processor, job.data)
                return success
        return False

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self._jobs:
            return None
        best_index = 0
        for index in range(1, len(self._jobs)):
            if self._jobs[index].priority > self._jobs[best_index].priority:
                best_index = index
        job = self._jobs.pop(best_index)
        return job.id, job.data