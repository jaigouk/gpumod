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

    def run(self, fn: Callable, data):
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
        self._jobs = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs = [job for job in self._jobs if job.id != job_id]
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, _ = self.retry_policy.run(processor, job.data)
                self._jobs.remove(job)
                return success
        return False

    def get_next_job(self):
        if not self._jobs:
            return None
        next_job = min(self._jobs, key=lambda job: (-job.priority, self._jobs.index(job)))
        return next_job.id, next_job.data