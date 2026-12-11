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
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = attempts
                if success:
                    self._jobs.pop(i)
                return success
        raise ValueError(f"Job with id '{job_id}' not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (lowest number? or highest number?)
        # The problem says "highest-priority job" — typically higher priority value means higher priority.
        # But it could also mean lower number = higher priority. Let's assume higher number = higher priority.
        # Actually, let's re-read: "return the highest-priority job's (id, data); FIFO order within the same priority."
        # We'll assume higher priority value = more important. If that's wrong, we can flip it.
        # Let's go with: higher priority number = higher priority.
        max_priority = max(job.priority for job in self._jobs)
        candidates = [job for job in self._jobs if job.priority == max_priority]
        # FIFO within same priority: the first one added (earliest index) is next
        next_job = candidates[0]
        return (next_job.id, next_job.data)