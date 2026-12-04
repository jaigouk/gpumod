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
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = attempts - 1 if not success else 0
                return success
        raise ValueError(f"Job with id {job_id} not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (assuming higher number = higher priority)
        max_priority = max(job.priority for job in self._jobs)
        # Among jobs with max priority, pick the first one added (FIFO)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None