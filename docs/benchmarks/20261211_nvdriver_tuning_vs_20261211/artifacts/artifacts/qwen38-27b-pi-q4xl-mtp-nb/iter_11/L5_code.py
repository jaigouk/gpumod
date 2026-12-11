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
        # Find the job by id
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

        # Find highest priority (highest number? or lowest?)
        # Typically higher priority number means higher priority. Let's assume higher priority value = more important.
        # But FIFO within same priority. So we need to sort by priority descending, then by insertion order ascending.
        # Let's track insertion order via index.

        max_priority = max(j.priority for j in self._jobs)
        candidates = [j for j in self._jobs if j.priority == max_priority]
        if not candidates:
            return None

        # FIFO: the first one added among those with max priority
        # Since _jobs is a list in insertion order, we can just pick the first one that has max priority
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)

        return None