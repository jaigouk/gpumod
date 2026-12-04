from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts_made = 0
        while attempts_made < self.max_attempts:
            try:
                fn(data)
                return (True, attempts_made + 1)
            except Exception:
                attempts_made += 1
        return (False, attempts_made)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: list[Job] = []
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries += attempts - 1
                if success:
                    self._jobs.remove(job)
                return success
        raise KeyError(f"Job {job_id!r} not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best = min(enumerate(self._jobs), key=lambda pair: (-pair[1].priority, pair[0]))
        job = best[1]
        return (job.id, job.data)