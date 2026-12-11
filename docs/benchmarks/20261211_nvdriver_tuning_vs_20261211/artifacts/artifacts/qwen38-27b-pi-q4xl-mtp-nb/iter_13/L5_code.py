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
        self._jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Job with id {job_id} already exists")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job with id {job_id} not found")
        job = self._jobs[job_id]
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        if success:
            del self._jobs[job_id]
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (FIFO within same priority)
        # We need to track insertion order. Let's use a list to track order.
        # Actually, Python dicts preserve insertion order since 3.7+.
        # So we can sort by -priority, and for same priority, the original insertion order is preserved.

        # To get FIFO within same priority, we need to sort stably by -priority only.
        # sorted() is stable, so items with same key retain their relative order (insertion order).

        sorted_jobs = sorted(self._jobs.values(), key=lambda j: -j.priority)
        next_job = sorted_jobs[0]
        return (next_job.id, next_job.data)