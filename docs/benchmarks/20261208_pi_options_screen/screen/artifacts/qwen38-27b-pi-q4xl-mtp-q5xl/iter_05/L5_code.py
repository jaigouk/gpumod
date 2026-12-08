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
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        for j in self._jobs:
            if j.id == job_id:
                job = j
                break
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (largest priority value means higher priority? 
        # Typically in job queues, higher number = higher priority. Let's assume that.)
        # But the problem says "highest-priority job". Usually priority 0 is default.
        # Let's assume larger number = higher priority. If not specified, we go with max priority.
        # FIFO within same priority: keep insertion order.

        # We need to find the job with the highest priority. Among those with the same highest priority, pick the first one added (FIFO).
        max_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None