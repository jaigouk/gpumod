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
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        for j in self._jobs:
            if j.id == job_id:
                job = j
                break
        if job is None:
            return False
        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (largest value? or smallest?) 
        # Typically higher priority number means higher priority, but let's assume larger priority value = higher priority.
        # Actually, "highest-priority" is ambiguous. Let's assume priority 0 is default, and higher numbers mean higher priority.
        # But wait, in many systems lower number = higher priority (like Unix nice). 
        # The problem says "highest-priority job". Let's assume larger priority value = higher priority.
        # Actually, let's re-read: "priority: int = 0". No explicit convention. I'll go with larger value = higher priority.

        # Sort by priority descending, then by insertion order (FIFO within same priority)
        # We need to preserve FIFO order within the same priority.

        max_priority = max(job.priority for job in self._jobs)
        candidates = [job for job in self._jobs if job.priority == max_priority]
        if not candidates:
            return None
        # First candidate in insertion order (FIFO)
        next_job = candidates[0]
        return (next_job.id, next_job.data)