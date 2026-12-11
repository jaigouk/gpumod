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
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by id
        target_job = None
        for job in self._jobs:
            if job.id == job_id:
                target_job = job
                break
        if target_job is None:
            return False

        success, attempts = self._retry_policy.run(processor, target_job.data)
        target_job.retries = attempts - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (stable sort preserves FIFO for same priority)
        # We need to find the highest priority job, and among those with the same priority, the one added first.
        # Since Python's sort is stable, if we sort by -priority only, items with the same priority retain their original order.
        sorted_jobs = sorted(self._jobs, key=lambda j: -j.priority)
        next_job = sorted_jobs[0]
        return (next_job.id, next_job.data)