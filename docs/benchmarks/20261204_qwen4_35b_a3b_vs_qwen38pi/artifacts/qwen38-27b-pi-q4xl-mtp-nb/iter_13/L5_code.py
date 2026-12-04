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
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = attempts - 1 if not success else 0
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (assuming higher priority number = higher priority? 
        # The problem says "highest-priority job". Let's assume higher priority value means higher priority.
        # But typically in queues, lower number might mean higher priority. However, without explicit spec,
        # let's look at common conventions. Often priority 0 is default. If we want "highest priority", 
        # it could mean the one that should be processed first. Let's assume higher priority value = more urgent.
        # Actually, let's re-read: "return the highest-priority job's (id, data); FIFO order within the same priority."
        # I'll assume higher priority number means higher priority. If that's wrong, it's a common ambiguity.
        # Let's pick the max priority, and among those, the first one added (FIFO).
        max_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None