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
            try:
                fn(data)
                return (True, attempts + 1)
            except Exception:
                attempts += 1
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by id
        target_job = None
        for job in self._jobs:
            if job.id == job_id:
                target_job = job
                break

        if target_job is None:
            return False

        policy = RetryPolicy()
        success, _ = policy.run(processor, target_job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        # Find highest priority (assume higher number = higher priority? or lower?)
        # The problem says "highest-priority job" — typically in job queues, 
        # higher priority value means more urgent. But let's assume standard: 
        # we want the job with the maximum priority value. If tied, FIFO (first added).

        # We need to pick the job with highest priority; among those, the first one added.
        best_idx = 0
        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > self._jobs[best_idx].priority:
                best_idx = i

        job = self._jobs.pop(best_idx)
        return (job.id, job.data)