"""A small, composable job queue built on the standard library only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple


@dataclass
class Job:
    """A single unit of work queued for processing."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. Backoff is computed but never actually slept."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def backoff(self, attempt: int) -> float:
        """Exponential backoff in seconds for a 1-based attempt number."""
        return float(2 ** max(0, attempt - 1)) * 0.1

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempt < self.max_attempts:
                    self.backoff(attempt)  # deliberately not time.sleep'd
                else:
                    return False, attempts
        return False, attempts


class JobQueue:
    """FIFO-within-priority queue of Jobs, processed through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._order: list[str] = []
        self.completed: list[str] = []

    # -- producers ------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job id: {job_id!r}")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order.append(job_id)

    # -- selection ------------------------------------------------------
    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job (lower int = higher priority),
        FIFO within equal priority."""
        if not self._order:
            return None
        index = min(range(len(self._order)), key=lambda i: self._jobs[self._order[i]].priority)
        job_id = self._order.pop(index)
        job = self._jobs.pop(job_id)
        return job.id, job.data

    def peek(self) -> Optional[Job]:
        if not self._order:
            return None
        index = min(range(len(self._order)), key=lambda i: self._jobs[self._order[i]].priority)
        return self._jobs[self._order[index]]

    # -- processing -----------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job's data via the composed RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        self._order.remove(job_id)
        if success:
            self._jobs.pop(job_id, None)
            self.completed.append(job_id)
        return success

    # -- introspection --------------------------------------------------
    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    @property
    def pending_ids(self) -> list:
        return list(self._order)