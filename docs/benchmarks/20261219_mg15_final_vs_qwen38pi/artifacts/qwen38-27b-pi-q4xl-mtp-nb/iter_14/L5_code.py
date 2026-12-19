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
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by id
        target_job = None
        for job in self._jobs:
            if job.id == job_id:
                target_job = job
                break
        if target_job is None:
            raise ValueError(f"Job with id '{job_id}' not found")

        # Use RetryPolicy to process the job
        success, attempts = self._retry_policy.run(processor, target_job.data)
        target_job.retries = attempts - 1 if success else attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority job (FIFO within same priority)
        # Higher priority number means higher priority
        max_priority = max(job.priority for job in self._jobs)
        # Return the first job with that priority (FIFO)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None