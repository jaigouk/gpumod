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
                return (True, attempts)
            except Exception:
                pass
        return (False, attempts)

class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        retry_policy = RetryPolicy()
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            return False
        success, _ = retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        self._jobs.sort(key=lambda j: (-j.priority, self._jobs.index(j)))
        return (self._jobs[0].id, self._jobs[0].data)