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
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        # Insert in order of priority (higher first), FIFO within same priority
        inserted = False
        for i, existing in enumerate(self._jobs):
            if existing.priority < priority:
                self._jobs.insert(i, job)
                inserted = True
                break
            elif existing.priority == priority:
                # Same priority, keep FIFO so continue scanning to find first lower or end
                pass
        if not inserted:
            self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job
        job = None
        for j in self._jobs:
            if j.id == job_id:
                job = j
                break
        if job is None:
            return False

        success, _ = self._retry_policy.run(processor, job.data)
        if success:
            # Remove the job from the queue
            self._jobs.remove(job)
        else:
            # Increment retries on failure
            job.retries += 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # The first job in the list is the highest priority, FIFO within same priority
        job = self._jobs[0]
        return (job.id, job.data)