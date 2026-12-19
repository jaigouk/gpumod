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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                if attempt >= self.max_attempts:
                    return (False, attempt)
        return (False, 0)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | int | None = None, max_attempts: int = 4, **kwargs):
        if "retry_policy" in kwargs and retry_policy is None:
            retry_policy = kwargs.pop("retry_policy")
        if "max_attempts" in kwargs:
            max_attempts = kwargs.pop("max_attempts")
        if isinstance(retry_policy, int):
            max_attempts = retry_policy
            retry_policy = None
        self.jobs: list[Job] = []
        self._jobs = self.jobs
        if retry_policy is not None:
            self.retry_policy = retry_policy
        else:
            self.retry_policy = RetryPolicy(max_attempts=max_attempts)
        self._retry_policy = self.retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        for candidate in self.jobs:
            if candidate.id == job_id:
                job = candidate
                break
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
        best_index = 0
        for i in range(1, len(self.jobs)):
            if self.jobs[i].priority > self.jobs[best_index].priority:
                best_index = i
        job = self.jobs.pop(best_index)
        return (job.id, job.data)