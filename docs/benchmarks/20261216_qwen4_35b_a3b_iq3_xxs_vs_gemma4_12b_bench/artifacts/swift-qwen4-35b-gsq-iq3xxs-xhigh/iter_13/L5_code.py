"""Composable job queue: Job (data), RetryPolicy (retry w/ backoff), JobQueue (orchestration)."""

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. Attempts are immediate (no sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        if self.max_attempts <= 0:
            return (False, 0)
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                continue
        return (False, self.max_attempts)


class JobQueue:
    """Holds Jobs and processes them through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._completed: set[str] = set()
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries += attempts
        self._completed.add(job_id)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        pending = [j for j in self._jobs.values() if j.id not in self._completed]
        if not pending:
            return None
        best = max(pending, key=lambda j: j.priority)  # max is stable -> FIFO on ties
        return (best.id, best.data)