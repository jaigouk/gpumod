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
        for _ in range(self.max_attempts):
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
        policy = RetryPolicy()
        # Find the job to get its data
        job_data = None
        for job in self._jobs:
            if job.id == job_id:
                job_data = job.data
                break
        if job_data is None:
            return False
        success, _ = policy.run(processor, job_data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Highest priority first (assuming higher number = higher priority), FIFO within same priority
        # Sort by priority descending, then by original insertion order (stable sort preserves insertion order for equal priorities)
        sorted_jobs = sorted(self._jobs, key=lambda j: -j.priority)
        next_job = sorted_jobs[0]
        return (next_job.id, next_job.data)