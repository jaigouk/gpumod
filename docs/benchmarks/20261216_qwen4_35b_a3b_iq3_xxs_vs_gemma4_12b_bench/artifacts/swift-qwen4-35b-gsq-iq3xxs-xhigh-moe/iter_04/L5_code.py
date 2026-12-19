"""Composable job queue: Job, RetryPolicy, JobQueue (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy: tries fn(data) up to max_attempts times."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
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
    """Priority queue (FIFO within equal priority) driven by a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._pending: List[Job] = []

    def __len__(self) -> int:
        return len(self._pending)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        if job_id in self._jobs:
            self._pending = [j for j in self._pending if j.id != job_id]
        self._jobs[job_id] = job
        self._pending.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._pending:
            return None
        index = max(
            range(len(self._pending)),
            key=lambda i: (self._pending[i].priority, -i),
        )
        job = self._pending.pop(index)
        return job.id, job.data