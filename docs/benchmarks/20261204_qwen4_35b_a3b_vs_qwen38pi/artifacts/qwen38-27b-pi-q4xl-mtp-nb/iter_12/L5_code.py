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

        success, attempts = self._retry_policy.run(processor, job.data)
        if success:
            # Remove the job from the queue on success
            self._jobs.remove(job)
        else:
            job.retries += 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (FIFO within same priority)
        # We need to preserve original order for FIFO within same priority
        # Use stable sort: sort by -priority, but Python's sort is stable so we can just sort by -priority
        # However, we want the first one in the list among those with highest priority
        # Let's find the max priority, then pick the first job with that priority
        max_priority = max(j.priority for j in self._jobs)
        for j in self._jobs:
            if j.priority == max_priority:
                return (j.id, j.data)
        return None