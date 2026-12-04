from dataclasses import dataclass, field
from typing import Callable, Optional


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
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = attempts
                if success:
                    self._jobs.pop(i)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find highest priority (assuming higher priority number = higher priority? 
        # The problem says "highest-priority job" but doesn't specify direction.
        # Typically in job queues, higher priority value means more important, or lower means more urgent.
        # Let's assume higher priority value is processed first based on common conventions unless specified otherwise.
        # However, some systems use lower numbers for higher priority (like Unix nice). 
        # Given the ambiguity, I'll assume that "highest-priority" means the job with the maximum priority value,
        # and FIFO within same priority. If they meant minimum, it would say "lowest".

        # Actually, let's reconsider: In many scheduling contexts, priority 0 is normal, higher numbers are more urgent.
        # Let's go with max priority value first.

        max_priority = max(job.priority for job in self._jobs)
        # Get the first job (FIFO) with that max priority
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None