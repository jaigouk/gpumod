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
                continue
        return (False, self.max_attempts)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None, max_attempts: int = 4):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy(max_attempts=max_attempts)
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def _remove_job(self, job_id: str) -> bool:
        for index, job in enumerate(self._jobs):
            if job.id == job_id:
                del self._jobs[index]
                return True
        return False

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            return False
        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries = attempts_made - 1 if attempts_made > 0 else 0
        if success:
            self._remove_job(job_id)
            return True
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        highest_priority = max(job.priority for job in self._jobs)
        for index, job in enumerate(self._jobs):
            if job.priority == highest_priority:
                del self._jobs[index]
                return (job.id, job.data)
        return None