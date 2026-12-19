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
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None, max_attempts: int = 4, **kwargs):
        if isinstance(retry_policy, int):
            max_attempts = retry_policy
            retry_policy = None
        if "policy" in kwargs:
            retry_policy = kwargs.pop("policy")
        if "max_attempts" in kwargs:
            max_attempts = kwargs.pop("max_attempts")
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy(max_attempts=max_attempts)
        self.jobs: list[Job] = []
        self._jobs = self.jobs
        self.queue = self.jobs

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self.jobs if j.id == job_id), None)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        if success:
            self.jobs.remove(job)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best_index = max(range(len(self.jobs)), key=lambda i: (self.jobs[i].priority, -i))
        job = self.jobs.pop(best_index)
        return (job.id, job.data)