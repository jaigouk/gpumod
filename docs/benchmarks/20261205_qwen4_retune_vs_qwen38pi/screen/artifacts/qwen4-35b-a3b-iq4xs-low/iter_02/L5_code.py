from dataclasses import dataclass, field
from typing import Callable, Any


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    max_attempts: int = 4

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            job = self._jobs[job_id]
            job.data = data
            job.priority = priority
            job.retries = 0
            return
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority, retries=0)
        self._order.append(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job_id = min(self._order, key=lambda jid: -self._jobs[jid].priority)
        job = self._jobs[job_id]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts
        return success

    def jobs(self) -> list[Job]:
        return [self._jobs[jid] for jid in self._order]