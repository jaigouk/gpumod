from dataclasses import dataclass, field
from typing import Callable, Optional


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
        self._jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self._jobs:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        job.retries += attempts
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._jobs:
            return None
        # Find the highest priority (assuming higher number = higher priority)
        # FIFO within same priority: we need to track insertion order
        # Let's use a list to maintain insertion order for jobs with same priority
        # Actually, dict in Python 3.7+ maintains insertion order
        # We want highest priority first, then FIFO (earliest added) among same priority

        # Get all jobs sorted by (-priority, insertion_order)
        # Since dict preserves insertion order, we can iterate and track
        best_job = None
        best_priority = -10**9
        for job in self._jobs.values():
            if job.priority > best_priority:
                best_priority = job.priority
                best_job = job
            elif job.priority == best_priority:
                # Keep the first one encountered (FIFO)
                pass

        if best_job is None:
            return None
        return (best_job.id, best_job.data)