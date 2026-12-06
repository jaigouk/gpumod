"""A composable job queue built from three small classes."""

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work queued for processing."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics.

    Attempts ``fn(data)`` up to ``max_attempts`` times, returning whether the
    call eventually succeeded and how many attempts were made. No sleeping is
    performed, so retries are instantaneous and tests stay fast.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Run ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                # Backoff would normally happen here; intentionally omitted.
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority job queue that delegates failure handling to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. FIFO order is preserved within equal priority."""
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` through the composed retry policy.

        Returns ``True`` if the job ultimately succeeded. The job is left in the
        queue; remove it by processing jobs in order or clearing the queue.
        """
        job = self._find(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return ``(id, data)`` of the highest-priority job, or ``None``."""
        if not self._jobs:
            return None
        job = max(self._jobs, key=lambda j: j.priority)
        return job.id, job.data

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None