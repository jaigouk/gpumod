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

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                policy = RetryPolicy()
                success, _ = policy.run(processor, job.data)
                self._jobs.pop(i)
                return success
        raise ValueError(f"Job with id '{job_id}' not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (largest value first? or smallest?)
        # The spec says "highest-priority job" — typically higher priority means processed first.
        # We'll assume higher priority number = higher priority. If ambiguous, we pick max priority.
        # FIFO within same priority: preserve insertion order for same priority.
        # Sort by priority descending, but keep original order for ties (stable sort).
        indexed_jobs = list(enumerate(self._jobs))
        indexed_jobs.sort(key=lambda x: -x[1].priority)
        job = indexed_jobs[0][1]
        return (job.id, job.data)