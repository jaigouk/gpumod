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
        attempts_made = 0
        while attempts_made < self.max_attempts:
            attempts_made += 1
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                continue
        return (False, attempts_made)


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._order: dict[str, int] = {}
        self._counter = 0
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self._jobs:
            self._order[job_id] = self._counter
            self._counter += 1
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        retry_policy = RetryPolicy(max_attempts=max(1, job.retries + 1)) if job.retries else self._retry_policy
        success, _ = retry_policy.run(processor, job.data)
        del self._jobs[job_id]
        self._order.pop(job_id, None)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = min(self._jobs.values(), key=lambda j: (-j.priority, self._order[j.id]))
        del self._jobs[job.id]
        self._order.pop(job.id, None)
        return (job.id, job.data)