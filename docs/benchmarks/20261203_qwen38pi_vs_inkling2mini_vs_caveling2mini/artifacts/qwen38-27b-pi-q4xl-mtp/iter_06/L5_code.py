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
        for _ in range(self.max_attempts):
            attempts += 1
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
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by id
        job = None
        for j in self._jobs:
            if j.id == job_id:
                job = j
                break
        if job is None:
            return False

        success, _ = self._retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        # Find the highest priority (assuming higher number = higher priority)
        # But typically in queues, lower number might mean higher priority.
        # The problem says "highest-priority job". Let's assume higher priority value means higher priority.
        # Actually, let's re-read: "return the highest-priority job's (id, data); FIFO order within the same priority."
        # Common convention: priority 0 is default, higher numbers are more urgent.
        # Let's sort by priority descending, then by insertion order (FIFO) for ties.

        # We need to find the job with the highest priority, and among those, the one added first (FIFO).
        max_priority = max(j.priority for j in self._jobs)

        # Find all jobs with max priority, return the first one added (lowest index)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)

        return None