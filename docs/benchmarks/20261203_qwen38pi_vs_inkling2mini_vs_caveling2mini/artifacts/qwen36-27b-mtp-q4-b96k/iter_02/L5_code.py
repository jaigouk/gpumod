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
                continue
        return (False, attempts)

class JobQueue:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best_job = None
        max_priority = float('-inf')
        for job in self.jobs.values():
            if job.priority > max_priority:
                max_priority = job.priority
                best_job = job
        return (best_job.id, best_job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        success, _ = self.retry_policy.run(processor, job.data)
        return success