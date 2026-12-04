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
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                if attempt == self.max_attempts:
                    return (False, attempts_made)
        return (False, attempts_made)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found")
        policy = RetryPolicy()
        success, attempts_made = policy.run(processor, job.data)
        job.retries = attempts_made - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Highest priority first; FIFO within same priority (stable sort preserves insertion order)
        best_index = max(range(len(self._jobs)), key=lambda i: self._jobs[i].priority)
        job = self._jobs.pop(best_index)
        return (job.id, job.data)