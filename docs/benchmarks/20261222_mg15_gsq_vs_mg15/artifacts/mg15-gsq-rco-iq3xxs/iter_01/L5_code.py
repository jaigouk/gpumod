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
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        if success:
            del self._jobs[job_id]
            self._order.remove(job_id)
        else:
            job.retries += attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job_id = max(
            self._order,
            key=lambda job_id: (self._jobs[job_id].priority, -self._order.index(job_id)),
        )
        job = self._jobs[job_id]
        return (job.id, job.data)