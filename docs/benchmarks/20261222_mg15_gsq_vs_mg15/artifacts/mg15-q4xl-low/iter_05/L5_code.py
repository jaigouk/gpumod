from dataclasses import dataclass, field
from typing import Callable
from collections import deque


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
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts_made = self._retry_policy.run(processor, job.data)
        job.retries = attempts_made
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._order:
            return None
        # Highest priority, FIFO within same priority (stable by insertion order)
        selected_id = max(
            self._order,
            key=lambda jid: self._jobs[jid].priority,
        )
        # max with key returns first maximal element in iteration order,
        # which preserves FIFO for ties.
        self._order.remove(selected_id)
        job = self._jobs.pop(selected_id)
        return (job.id, job.data)