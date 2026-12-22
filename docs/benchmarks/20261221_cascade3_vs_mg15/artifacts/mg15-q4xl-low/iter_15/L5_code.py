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
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: list[Job] = []
        self._counter = 0
        self._sequence: dict[str, int] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)
        self._sequence[job_id] = self._counter
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        for candidate in self._jobs:
            if candidate.id == job_id:
                job = candidate
                break
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if attempts > 0 else 0
        if success:
            self._jobs.remove(job)
            self._sequence.pop(job_id, None)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = max(self._jobs, key=lambda j: (j.priority, -self._sequence.get(j.id, 0)))
        self._jobs.remove(job)
        self._sequence.pop(job.id, None)
        return (job.id, job.data)