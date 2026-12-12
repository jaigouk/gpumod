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
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Job {job_id} already exists")
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")
        job = self._jobs[job_id]
        policy = RetryPolicy(max_attempts=4)
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._order:
            return None
        # Find highest priority (largest priority value), FIFO within same priority
        best_priority = -1
        for job_id in self._order:
            p = self._jobs[job_id].priority
            if p > best_priority:
                best_priority = p
        # Get the first job (FIFO) with that highest priority
        for job_id in self._order:
            if self._jobs[job_id].priority == best_priority:
                return (job_id, self._jobs[job_id].data)
        return None