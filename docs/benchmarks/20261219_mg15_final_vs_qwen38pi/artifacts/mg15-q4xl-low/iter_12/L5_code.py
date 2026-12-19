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
    def __init__(self, max_attempts: int = 4, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy(max_attempts=max_attempts)
        self.jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for index, job in enumerate(self.jobs):
            if job.id == job_id:
                success, attempts = self.retry_policy.run(processor, job.data)
                job.retries = attempts
                if success:
                    del self.jobs[index]
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best_index = 0
        for i in range(1, len(self.jobs)):
            if self.jobs[i].priority > self.jobs[best_index].priority:
                best_index = i
        job = self.jobs.pop(best_index)
        return (job.id, job.data)