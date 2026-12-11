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
        self._jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' not found")
        job = self._jobs[job_id]
        policy = RetryPolicy(max_attempts=4)
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts - 1 if not success else 0
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (highest number = highest priority), FIFO within same priority
        # We need to track insertion order for FIFO. Since we're using a dict, Python 3.7+ preserves insertion order.
        # But we need to get the job with the highest priority first, and among those, the one inserted earliest.
        best_job = None
        for job in self._jobs.values():
            if best_job is None or job.priority > best_job.priority:
                best_job = job
        return (best_job.id, best_job.data)