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
                return True, attempts
            except Exception:
                continue
        return False, attempts

class JobQueue:
    def __init__(self, retry_policy=None):
        self.jobs = {}
        self.job_order = []
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self.jobs:
            self.job_order.append(job_id)
        self.jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        best = None
        for job_id in self.job_order:
            job = self.jobs.get(job_id)
            if job is None:
                continue
            if best is None or job.priority > best.priority:
                best = job
        if best is None:
            return None
        return best.id, best.data