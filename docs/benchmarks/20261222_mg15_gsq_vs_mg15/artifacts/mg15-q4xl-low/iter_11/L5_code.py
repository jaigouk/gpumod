from dataclasses import dataclass, field
from typing import Callable, Optional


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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                continue
        return (False, self.max_attempts)


class JobQueue:
    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.jobs: list[Job] = []
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for index, job in enumerate(self.jobs):
            if job.id == job_id:
                success, attempts = self.retry_policy.run(processor, job.data)
                job.retries = attempts
                if success:
                    self.jobs.pop(index)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best_index = min(range(len(self.jobs)), key=lambda i: (-self.jobs[i].priority, i))
        job = self.jobs.pop(best_index)
        return (job.id, job.data)