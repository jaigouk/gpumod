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
    def __init__(self, retry_policy: RetryPolicy | None = None, max_attempts: int = 4):
        self.jobs: list[Job] = []
        if isinstance(retry_policy, int):
            self.retry_policy = RetryPolicy(max_attempts=retry_policy)
        elif retry_policy is not None:
            self.retry_policy = retry_policy
        else:
            self.retry_policy = RetryPolicy(max_attempts=max_attempts)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self.jobs:
            if job.id == job_id:
                success, attempts = self.retry_policy.run(processor, job.data)
                if attempts > 1:
                    job.retries += attempts - 1
                if success:
                    self.jobs.remove(job)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        max_priority = max(job.priority for job in self.jobs)
        for index, job in enumerate(self.jobs):
            if job.priority == max_priority:
                self.jobs.pop(index)
                return (job.id, job.data)
        return None