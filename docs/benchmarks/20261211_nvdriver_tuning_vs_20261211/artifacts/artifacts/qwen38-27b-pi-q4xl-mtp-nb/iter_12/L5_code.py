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

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            return False
        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        if not success:
            # Remove the job from the queue on failure? The spec doesn't say explicitly.
            # But process_job returns bool indicating success/failure of processing.
            # Let's keep it simple: return success status.
            pass
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Highest priority first (higher number = higher priority), FIFO within same priority
        # Sort by priority descending, then by insertion order (which is the natural list order for stable sort)
        indexed_jobs = [(i, j) for i, j in enumerate(self._jobs)]
        # We want highest priority first. If we use min with a key of (-priority, index), that gives us highest priority and earliest index first.
        best_idx, best_job = min(indexed_jobs, key=lambda x: (-x[1].priority, x[0]))
        return (best_job.id, best_job.data)