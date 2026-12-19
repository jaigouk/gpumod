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
            try:
                fn(data)
                return True, attempts + 1
            except Exception:
                attempts += 1
        return False, attempts

class JobQueue:
    def __init__(self):
        self.jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs.append(new_job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        target_idx = -1
        for i, job in enumerate(self.jobs):
            if job.id == job_id:
                target_idx = i
                break

        if target_idx == -1:
            return False

        job_to_process = self.jobs.pop(target_idx)
        policy = RetryPolicy()
        success, _ = policy.run(processor, job_to_process.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None

        max_priority = max(job.priority for job in self.jobs)
        for i, job in enumerate(self.jobs):
            if job.priority == max_priority:
                removed_job = self.jobs.pop(i)
                return removed_job.id, removed_job.data