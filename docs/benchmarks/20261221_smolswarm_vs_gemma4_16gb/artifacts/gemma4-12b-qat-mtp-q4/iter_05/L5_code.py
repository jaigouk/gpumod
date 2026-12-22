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
        attempts_made = 0
        while attempts_made < self.max_attempts:
            try:
                fn(data)
                return True, attempts_made + 1
            except Exception:
                attempts_made += 1
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self.jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs.append(new_job)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None

        # Find the highest priority value currently in the queue
        max_priority = max(job.priority for job in self.jobs)

        # Find the first index matching that priority (FIFO)
        for i, job in enumerate(self.jobs):
            if job.priority == max_priority:
                target = self.jobs.pop(i)
                return target.id, target.data

        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by ID
        job = next((j for j in self.jobs if j.id == job_id), None)
        if not job:
            return False

        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        return success