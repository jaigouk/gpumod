from dataclasses import dataclass, field
from typing import Callable, Any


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
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by id
        target_job = None
        for job in self._jobs:
            if job.id == job_id:
                target_job = job
                break
        if target_job is None:
            raise ValueError(f"Job with id '{job_id}' not found")

        success, attempts = self._retry_policy.run(processor, target_job.data)
        target_job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (stable sort preserves FIFO for same priority)
        # We need to pick the highest priority job with FIFO within same priority.
        # Since we append in order, we can just find the max priority and then the first one with that priority.
        max_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None