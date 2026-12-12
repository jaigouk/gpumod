"""A small, composable job queue with retry-with-backoff support.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy, decoupled from any queue mechanics."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.base_delay = 0.1  # conceptual backoff unit; never actually slept

    def backoff(self, attempt: int) -> float:
        """Exponential backoff for the given (1-based) attempt number."""
        return self.base_delay * (2 ** (attempt - 1))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)``. No sleeping is performed.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    """Orchestrates :class:`Job` instances using a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: list[Job] = []
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def get_job(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for the job identified by ``job_id``.

        All retry logic is delegated to the composed :class:`RetryPolicy`.
        """
        job = self.get_job(job_id)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest priority first; FIFO within the same priority."""
        if not self._jobs:
            return None
        best = max(self._jobs, key=lambda job: job.priority)
        return best.id, best.data

    def __len__(self) -> int:
        return len(self._jobs)