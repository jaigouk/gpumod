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
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            # Update existing job
            self._jobs[job_id].data = data
            self._jobs[job_id].priority = priority
        else:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
            self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._order:
            return None
        # Find highest priority (assuming higher number = higher priority)
        # FIFO within same priority means we pick the earliest added among those with max priority
        max_priority = max(self._jobs[jid].priority for jid in self._order)
        # Get all jobs with max priority, pick the one that was added first (smallest index in _order)
        candidates = [jid for jid in self._order if self._jobs[jid].priority == max_priority]
        # The first one in _order among candidates is the FIFO one
        job_id = candidates[0]
        return (job_id, self._jobs[job_id].data)