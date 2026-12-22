from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self, max_attempts: int = 4):
        self.retry_policy = RetryPolicy(max_attempts=max_attempts)
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if attempts > 0 else 0
        if success:
            self._remove(job_id)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._order:
            return None
        # Highest priority, FIFO within same priority: first in _order with max priority
        next_id = max(self._order, key=lambda jid: self._jobs[jid].priority)
        job = self._jobs[next_id]
        self._remove(next_id)
        return (job.id, job.data)

    def _remove(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        if job_id in self._order:
            self._order.remove(job_id)