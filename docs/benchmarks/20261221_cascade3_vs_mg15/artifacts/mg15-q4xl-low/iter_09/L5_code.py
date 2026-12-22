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
        self._jobs: dict[str, Job] = {}
        self._order: dict[str, int] = {}
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order[job_id] = self._counter
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        retry_policy = RetryPolicy()
        success, _attempts = retry_policy.run(processor, job.data)
        if success:
            self._jobs.pop(job_id, None)
            self._order.pop(job_id, None)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        next_job = max(
            self._jobs.values(),
            key=lambda job: (job.priority, -self._order.get(job.id, 0)),
        )
        self._jobs.pop(next_job.id, None)
        self._order.pop(next_job.id, None)
        return (next_job.id, next_job.data)