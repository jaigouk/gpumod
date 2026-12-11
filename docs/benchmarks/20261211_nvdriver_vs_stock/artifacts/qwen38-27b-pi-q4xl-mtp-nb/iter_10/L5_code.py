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
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                success, _ = self._retry_policy.run(processor, job.data)
                return success
        raise ValueError(f"Job with id '{job_id}' not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (assuming higher number = higher priority)
        # But we need to determine what "highest-priority" means.
        # The problem says "highest-priority job's (id, data); FIFO order within the same priority."
        # Typically, higher priority value means higher priority, or lower? Let's assume higher number = higher priority.
        # We'll find the max priority, then return the first one with that priority (FIFO).
        max_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None