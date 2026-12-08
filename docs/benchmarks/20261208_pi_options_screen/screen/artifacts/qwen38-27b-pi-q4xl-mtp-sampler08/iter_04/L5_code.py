from dataclasses import dataclass, field
from typing import Callable, Optional
from collections import deque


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
        self._order: list[str] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        if success:
            # Remove from queue
            del self._jobs[job_id]
            self._order.remove(job_id)
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._jobs:
            return None
        # Find highest priority (largest priority value first, but let's assume higher priority number = higher priority)
        # Wait, typically priority 0 is default, higher numbers might mean higher priority. Let's assume higher priority int = higher priority.
        # We need to find the job with the highest priority, and among those, the one added first (FIFO).
        best_job_id = None
        best_priority = float('-inf')
        for job_id in self._order:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                if job.priority > best_priority or (job.priority == best_priority and best_job_id is None):
                    # If same priority, we want the first one in _order that has this priority
                    # Since we iterate in _order, the first one we see with the max priority is the FIFO one.
                    # But we need to track the max priority across all, then pick the first one with that priority.
                    pass

        # Two-pass approach:
        max_priority = float('-inf')
        for job_id in self._order:
            if job_id in self._jobs:
                if self._jobs[job_id].priority > max_priority:
                    max_priority = self._jobs[job_id].priority

        for job_id in self._order:
            if job_id in self._jobs and self._jobs[job_id].priority == max_priority:
                return (job_id, self._jobs[job_id].data)

        return None