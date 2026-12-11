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
        self._jobs: dict[str, Job] = {}
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (FIFO within same priority)
        # We need to track insertion order. Let's use a list to track order.
        # Actually, let's refactor to keep an ordered list of job IDs or just sort by priority and then by some index.
        # Since Python 3.7+ dicts maintain insertion order, we can sort items by (-priority, original_index).
        # But we don't have original index stored. Let's use a separate list for ordering or just rely on dict order.
        # To get FIFO within same priority, we need to know the insertion order.
        # Let's iterate through self._jobs (which preserves insertion order) and find the highest priority.
        # For ties in priority, the first one encountered in insertion order wins.

        best_job = None
        for job in self._jobs.values():
            if best_job is None or job.priority > best_job.priority:
                best_job = job
        if best_job is None:
            return None
        return (best_job.id, best_job.data)