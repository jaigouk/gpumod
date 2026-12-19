"""A small, composable job queue built from three pieces: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple


@dataclass
class Job:
    """A unit of work moving through the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics (without actually sleeping)."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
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
    """Orchestrates Jobs using a RetryPolicy (composition, not reimplementation)."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Highest priority job's (id, data); FIFO within equal priority."""
        best: Optional[Job] = None
        for job in self._jobs.values():
            if best is None or job.priority > best.priority:
                best = job
        if best is None:
            return None
        return best.id, best.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1

        if success:
            del self._jobs[job_id]

        return success

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs