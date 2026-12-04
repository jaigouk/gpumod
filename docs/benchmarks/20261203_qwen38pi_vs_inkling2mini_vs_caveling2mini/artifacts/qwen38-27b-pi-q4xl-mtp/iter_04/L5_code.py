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
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                policy = RetryPolicy()
                success, attempts = policy.run(processor, job.data)
                job.retries = attempts
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, but maintain FIFO order for same priority
        # We need to find the highest priority job with earliest insertion time
        best_index = 0
        best_priority = self._jobs[0].priority
        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > best_priority:
                best_priority = self._jobs[i].priority
                best_index = i
        job = self._jobs[best_index]
        return (job.id, job.data)