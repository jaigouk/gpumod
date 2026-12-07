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
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = attempts - 1 if not success else 0
                return success
        raise ValueError(f"Job with id '{job_id}' not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority job (assuming higher priority number = higher priority)
        # But typically in queues, lower number might mean higher priority. Let's assume
        # that higher priority value means it should be processed first.
        # Actually, let me re-read: "highest-priority job". In many systems, priority 0 is lowest,
        # and higher numbers are higher priority. Let's go with that assumption.

        # We need to find the job with the highest priority value.
        # Among jobs with the same priority, FIFO order (first added first).

        max_priority = max(job.priority for job in self._jobs)

        # Find the first job with max_priority (FIFO within same priority)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)

        return None