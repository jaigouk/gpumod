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
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (lowest number? or highest number?)
        # "highest-priority" typically means the one that should be processed first.
        # Let's assume higher priority value = higher priority.
        # FIFO within same priority: need to track insertion order.
        # Since dict in Python 3.7+ maintains insertion order, we can iterate and pick the one with max priority, breaking ties by earliest insertion.
        best_job_id = None
        best_priority = -1
        for job_id, job in self._jobs.items():
            if job.priority > best_priority:
                best_priority = job.priority
                best_job_id = job_id
        if best_job_id is None:
            return None
        job = self._jobs[best_job_id]
        return (job.id, job.data)