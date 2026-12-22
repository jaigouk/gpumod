from dataclasses import dataclass
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts_made = 0
        while attempts_made < self.max_attempts:
            try:
                fn(data)
                return True, attempts_made + 1
            except Exception:
                attempts_made += 1
        return False, self.max_attempts


class JobQueue:
    def __init__(self):
        self._jobs = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(job_id, data, priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                self._jobs.pop(i)
                success, _ = self._retry_policy.run(processor, job.data)
                return success
        return False

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None

        max_priority = max(job.priority for job in self._jobs)

        for i, job in enumerate(self._jobs):
            if job.priority == max_priority:
                removed_job = self._jobs.pop(i)
                return removed_job.id, removed_job.data

        return None