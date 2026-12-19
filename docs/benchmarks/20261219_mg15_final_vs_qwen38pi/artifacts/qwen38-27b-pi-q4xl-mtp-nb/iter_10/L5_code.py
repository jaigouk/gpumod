from dataclasses import dataclass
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
        job = None
        for j in self._jobs:
            if j.id == job_id:
                job = j
                break
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (largest priority value first), FIFO within same priority
        max_priority = max(j.priority for j in self._jobs)
        candidates = [j for j in self._jobs if j.priority == max_priority]
        # FIFO: the first one added with that priority
        next_job = candidates[0]
        return (next_job.id, next_job.data)