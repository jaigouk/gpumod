from dataclasses import dataclass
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
        attempts_made = 0
        for _ in range(max(0, self.max_attempts)):
            attempts_made += 1
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made


class JobQueue:
    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for index, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts_made = self.retry_policy.run(processor, job.data)
                job.retries = attempts_made
                if success:
                    self._jobs.pop(index)
                return success
        return False

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._jobs:
            return None
        highest_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == highest_priority:
                return job.id, job.data
        return None