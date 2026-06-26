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
        while True:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                if attempts >= self.max_attempts:
                    return (False, attempts)

class JobQueue:
    def __init__(self):
        self.jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self.jobs if j.id == job_id), None)
        if job is None:
            return False
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        if not success:
            job.retries += attempts - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        self.jobs.sort(key=lambda j: -j.priority)
        return (self.jobs[0].id, self.jobs[0].data)