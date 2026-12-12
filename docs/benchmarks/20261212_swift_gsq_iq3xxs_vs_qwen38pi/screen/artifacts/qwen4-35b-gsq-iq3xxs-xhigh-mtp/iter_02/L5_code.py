"""A small, composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no real sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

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
    """Priority queue of :class:`Job` objects driven by a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: List[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def find_job(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def get_next_job(self) -> Tuple[str, dict] | None:
        """Pop and return ``(id, data)`` of the highest-priority job.

        FIFO order within the same priority. ``None`` if the queue is empty.
        """
        if not self._jobs:
            return None
        best = 0
        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > self._jobs[best].priority:
                best = i
        job = self._jobs.pop(best)
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job with the given id, using RetryPolicy."""
        job = self.find_job(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def remove_job(self, job_id: str) -> bool:
        job = self.find_job(job_id)
        if job is None:
            return False
        self._jobs.remove(job)
        return True

    @property
    def jobs(self) -> List[Job]:
        return list(self._jobs)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return self.find_job(job_id) is not None