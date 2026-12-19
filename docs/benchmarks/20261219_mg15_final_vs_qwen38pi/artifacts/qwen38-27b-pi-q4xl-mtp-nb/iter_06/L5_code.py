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
            # Remove the job from the queue on success
            self._jobs.remove(job)
        else:
            job.retries += 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (largest priority value? or smallest?). 
        # Typically higher priority means more urgent. Let's assume higher priority value = higher priority.
        # FIFO within same priority: preserve insertion order for same priority.
        # We need to find the job with the highest priority, and among those, the first one added (FIFO).

        # Sort by priority descending, but stable sort preserves original order for equal priorities.
        # But we don't want to modify the list. Let's find the best candidate manually.

        best_index = 0
        best_priority = self._jobs[0].priority

        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > best_priority:
                best_priority = self._jobs[i].priority
                best_index = i

        job = self._jobs[best_index]
        return (job.id, job.data)