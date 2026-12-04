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
        self._jobs: list[Job] = []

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

        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        if success:
            # Remove the job from the queue
            self._jobs.remove(job)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (largest priority value), FIFO within same priority
        max_priority = max(j.priority for j in self._jobs)
        candidates = [j for j in self._jobs if j.priority == max_priority]
        # First one in list order is the earliest added (FIFO)
        next_job = candidates[0]
        return (next_job.id, next_job.data)