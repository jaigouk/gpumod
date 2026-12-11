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
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        # Insert in order: higher priority first, FIFO within same priority
        inserted = False
        for i, existing in enumerate(self._jobs):
            if priority > existing.priority:
                self._jobs.insert(i, job)
                inserted = True
                break
            elif priority == existing.priority:
                # Keep going to maintain FIFO within same priority (insert after all same-priority jobs that came earlier)
                continue
        if not inserted:
            self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, _ = self._retry_policy.run(processor, job.data)
                return success
        raise ValueError(f"Job with id '{job_id}' not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # The first job in the list is the highest priority (and FIFO within same priority)
        next_job = self._jobs[0]
        return (next_job.id, next_job.data)