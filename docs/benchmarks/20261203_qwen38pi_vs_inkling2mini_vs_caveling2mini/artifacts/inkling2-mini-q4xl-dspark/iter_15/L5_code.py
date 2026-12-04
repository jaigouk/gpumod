from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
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
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs[job_id]
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += max(0, attempts - 1)

        if success:
            self._jobs.pop(job_id)
            self._order.remove(job_id)

        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        best_id = None
        best_priority = None

        for job_id in self._order:
            job = self._jobs.get(job_id)
            if job is None:
                continue
            if best_id is None or job.priority > best_priority:
                best_id = job_id
                best_priority = job.priority

        if best_id is None:
            return None

        return best_id, self._jobs[best_id].data