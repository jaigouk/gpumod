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
        self.jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        if job_id not in self.jobs:
            self._order.append(job_id)
        self.jobs[job_id] = job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        retry_policy = RetryPolicy()
        success, attempts = retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._order:
            return None
        best_id = None
        best_priority = None
        for job_id in self._order:
            job = self.jobs.get(job_id)
            if job is None:
                continue
            if best_priority is None or job.priority > best_priority:
                best_id = job_id
                best_priority = job.priority
        if best_id is None:
            return None
        job = self.jobs[best_id]
        return (job.id, job.data)