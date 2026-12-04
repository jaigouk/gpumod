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
                pass
        return (False, attempts)

class JobQueue:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        job = self.jobs[job_id]
        success, _ = self.policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best_id = None
        best_priority = -float('inf')
        for jid, job in self.jobs.items():
            if job.priority > best_priority:
                best_priority = job.priority
                best_id = jid
        if best_id is None:
            return None
        job = self.jobs.pop(best_id)
        return (job.id, job.data)