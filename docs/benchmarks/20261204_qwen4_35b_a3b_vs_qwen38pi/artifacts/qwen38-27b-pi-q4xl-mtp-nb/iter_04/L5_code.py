from dataclasses import dataclass, field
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
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by id
        target_job = None
        for job in self._jobs:
            if job.id == job_id:
                target_job = job
                break

        if target_job is None:
            return False

        policy = RetryPolicy()
        success, _ = policy.run(processor, target_job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        # Sort by priority descending, then by insertion order (stable sort preserves FIFO within same priority)
        # We need to find the highest priority job that appears first in insertion order among those with max priority
        max_priority = max(job.priority for job in self._jobs)
        candidates = [job for job in self._jobs if job.priority == max_priority]
        # Since we want FIFO within same priority, take the first one in original list order
        next_job = candidates[0]

        # Remove it from the queue
        self._jobs.remove(next_job)

        return (next_job.id, next_job.data)