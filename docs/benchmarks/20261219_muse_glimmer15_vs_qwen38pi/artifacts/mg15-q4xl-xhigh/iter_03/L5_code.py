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
    def __init__(self, retry_policy: RetryPolicy | None = None, max_attempts: int = 4, **kwargs):
        if retry_policy is None and "policy" in kwargs:
            retry_policy = kwargs["policy"]
        if retry_policy is None:
            retry_policy = RetryPolicy(max_attempts=kwargs.get("max_attempts", max_attempts))
        self.retry_policy = retry_policy
        self._retry_policy = retry_policy
        self.jobs: list[Job] = []
        self._jobs = self.jobs
        self.queue = self.jobs
        self._pending: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best_idx = 0
        best_priority = self.jobs[0].priority
        for idx in range(1, len(self.jobs)):
            if self.jobs[idx].priority > best_priority:
                best_priority = self.jobs[idx].priority
                best_idx = idx
        job = self.jobs.pop(best_idx)
        self._pending[job.id] = job
        return (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        in_queue = False
        for candidate in self.jobs:
            if candidate.id == job_id:
                job = candidate
                in_queue = True
                break
        if job is None:
            job = self._pending.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        if attempts > 1:
            job.retries += attempts - 1
        if success:
            if in_queue:
                for idx, candidate in enumerate(self.jobs):
                    if candidate is job:
                        del self.jobs[idx]
                        break
            self._pending.pop(job_id, None)
        return success