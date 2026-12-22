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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                continue
        return (False, self.max_attempts)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._jobs: list[Job] = []
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = attempts - 1 if success else attempts
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Highest priority first; stable sort preserves FIFO within same priority.
        self._jobs.sort(key=lambda job: -job.priority)
        job = self._jobs.pop(0)
        return (job.id, job.data)