from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0
    _seq: int = field(default=0, repr=False, compare=False)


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
        self._jobs: list[Job] = []
        self._seq = 0
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._seq += 1
        self._jobs.append(Job(id=job_id, data=data, priority=priority, _seq=self._seq))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, attempts = self.retry_policy.run(processor, job.data)
                job.retries = attempts
                if success:
                    self._jobs.remove(job)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = max(self._jobs, key=lambda j: (j.priority, -j._seq))
        self._jobs.remove(job)
        return (job.id, job.data)