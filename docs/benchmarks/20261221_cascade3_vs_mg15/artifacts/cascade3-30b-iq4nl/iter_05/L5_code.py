from dataclasses import dataclass
from typing import Callable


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
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    break
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        idx = next((i for i, j in enumerate(self._jobs) if j.id == job_id), None)
        if idx is None:
            return False
        success, attempts = self._retry_policy.run(processor, self._jobs[idx].data)
        self._jobs[idx].retries = attempts
        if success:
            del self._jobs[idx]
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        sorted_jobs = sorted(enumerate(self._jobs), key=lambda x: (-x[1].priority, x[0]))
        next_job = sorted_jobs[0][1]
        return next_job.id, next_job.data