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
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        policy = RetryPolicy()
        success, attempts_made = policy.run(processor, job.data)
        job.retries = attempts_made - 1 if attempts_made > 0 else 0
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        highest_priority = max(job.priority for job in self._jobs.values())
        for job_id in self._order:
            job = self._jobs.get(job_id)
            if job is not None and job.priority == highest_priority:
                del self._jobs[job_id]
                self._order.remove(job_id)
                return (job.id, job.data)
        return None