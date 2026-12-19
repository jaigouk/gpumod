"""Composable job queue: Job (data), RetryPolicy (retry logic), JobQueue (orchestration)."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics (no actual sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                pass
        return False, attempts


class JobQueue:
    """Orchestrates Jobs, delegating retry concerns to a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: dict = {}
        self._policy = policy if policy is not None else RetryPolicy()

    @property
    def policy(self) -> RetryPolicy:
        return self._policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def remove_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.pop(job_id, None)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        best = None
        for job in self._jobs.values():  # dict keeps insertion order -> FIFO per priority
            if best is None or job.priority > best.priority:
                best = job
        if best is None:
            return None
        return best.id, best.data