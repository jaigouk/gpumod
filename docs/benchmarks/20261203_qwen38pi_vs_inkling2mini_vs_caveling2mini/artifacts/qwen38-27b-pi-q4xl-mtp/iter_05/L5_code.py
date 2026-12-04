from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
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
        self._jobs: List[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, _ = self._retry_policy.run(processor, job.data)
                return success
        raise ValueError(f"Job with id '{job_id}' not found")

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (assuming higher number = higher priority)
        max_priority = max(job.priority for job in self._jobs)
        # Among jobs with max priority, pick the first one added (FIFO)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None