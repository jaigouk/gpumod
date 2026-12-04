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
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (FIFO within same priority)
        # We need to track insertion order. Let's use a list of job ids in insertion order.
        # But we only have _jobs as dict. In Python 3.7+, dict preserves insertion order.
        # So we can iterate over items and find the one with highest priority, breaking ties by earliest insertion.
        best = None
        for job_id, job in self._jobs.items():
            if best is None:
                best = (job.priority, job_id)
            else:
                if job.priority > best[0]:
                    best = (job.priority, job_id)
                # If same priority, keep the earlier one (first encountered in dict order = insertion order)
        return (best[1], self._jobs[best[1]].data)