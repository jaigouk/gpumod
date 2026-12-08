from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple, Optional
from collections import deque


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
        self._jobs: List[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._find_job(job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        if success:
            self._remove_job(job_id)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (largest priority value)
        max_priority = max(job.priority for job in self._jobs)
        # Get first job with that priority (FIFO)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None

    def _find_job(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def _remove_job(self, job_id: str) -> None:
        self._jobs = [job for job in self._jobs if job.id != job_id]