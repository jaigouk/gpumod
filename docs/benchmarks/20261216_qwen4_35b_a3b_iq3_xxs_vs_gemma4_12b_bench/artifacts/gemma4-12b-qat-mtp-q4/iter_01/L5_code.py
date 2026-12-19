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

    def run(self, fn: Callable, data: dict) -> tuple[bool, int]:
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
    def __init__(self):
        self.jobs = []
        self.retry_policy = RetryPolicy()
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        # Store as (-priority, counter, job_object) to facilitate:
        # 1. Highest priority first (lowest negative priority)
        # 2. FIFO order for same priority (lowest counter)
        self.jobs.append((-priority, self._counter, job))
        self._counter += 1
        self.jobs.sort()

    def process_job(self, job_id: str, processor: Callable) -> bool:
        target_job = None
        for _, _, job in self.jobs:
            if job.id == job_id:
                target_job = job
                break

        if target_job:
            success, attempts = self.retry_policy.run(processor, target_job.data)
            target_job.retries = attempts
            return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None

        _, _, job = self.jobs.pop(0)
        return job.id, job.data