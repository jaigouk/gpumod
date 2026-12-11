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
    def __init__(self):
        self._jobs: list[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        success, _ = self._retry_policy.run(processor, {})
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (lowest number? or highest number?)
        # Typically higher priority value means higher priority. Let's assume that.
        # Sort by priority descending, then by insertion order (FIFO) within same priority.
        # We'll use a stable sort approach: iterate and track the best candidate.
        best_idx = 0
        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > self._jobs[best_idx].priority:
                best_idx = i
        job = self._jobs[best_idx]
        return (job.id, job.data)