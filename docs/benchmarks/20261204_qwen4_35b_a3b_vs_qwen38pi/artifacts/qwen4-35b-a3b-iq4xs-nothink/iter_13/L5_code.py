from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self._max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts_made = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                continue
        return (False, attempts_made)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._jobs: list[Job] = []
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries += attempts - 1
                if not success:
                    self._jobs.pop(i)
                return success
        raise KeyError(f"Job {job_id!r} not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best_index = min(
            range(len(self._jobs)),
            key=lambda i: (-self._jobs[i].priority, i),
        )
        job = self._jobs[best_index]
        return (job.id, job.data)