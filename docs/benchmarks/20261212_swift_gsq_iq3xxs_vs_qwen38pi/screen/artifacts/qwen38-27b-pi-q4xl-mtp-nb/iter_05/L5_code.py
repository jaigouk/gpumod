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
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self._jobs:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
            self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, _ = self._retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._order:
            return None
        # Find the highest priority (largest priority value first), FIFO within same priority
        best_id = None
        best_priority = None
        for job_id in self._order:
            if job_id not in self._jobs:
                continue
            job = self._jobs[job_id]
            if best_priority is None or job.priority > best_priority:
                best_priority = job.priority
                best_id = job_id
        if best_id is None:
            return None
        job = self._jobs[best_id]
        # Remove from queue after getting next job
        del self._jobs[best_id]
        self._order.remove(best_id)
        return (job.id, job.data)