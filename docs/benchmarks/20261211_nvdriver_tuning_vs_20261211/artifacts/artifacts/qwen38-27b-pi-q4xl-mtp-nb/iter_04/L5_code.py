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
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            return False
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (largest priority value? or smallest?)
        # Typically higher priority number means higher priority, but let's assume larger = higher priority.
        # Actually, convention varies. Let's assume higher priority value = more important.
        # We need to find the job with the highest priority, and among those, the one added first (FIFO).
        max_priority = max(j.priority for j in self._jobs)
        candidates = [j for j in self._jobs if j.priority == max_priority]
        # FIFO: the first one added among candidates
        next_job = candidates[0]
        return (next_job.id, next_job.data)