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
                pass
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if any(job.id == job_id for job in self._jobs):
            raise ValueError(f"job id already exists: {job_id}")
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, attempts = self.retry_policy.run(processor, job.data)
                job.retries = attempts - 1 if attempts > 1 else 0
                return success
        raise KeyError(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == best_priority:
                return job.id, job.data
        return None