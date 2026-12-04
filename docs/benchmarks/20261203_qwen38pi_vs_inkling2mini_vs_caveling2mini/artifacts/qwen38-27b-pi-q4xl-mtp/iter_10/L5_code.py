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

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self._jobs:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        policy = RetryPolicy()
        success, _ = policy.run(processor, self._jobs[job_id].data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (FIFO within same priority)
        # We need to track insertion order. Let's use a list to maintain order.
        # Actually, let's restructure to keep an ordered list of job ids.
        if not hasattr(self, '_order'):
            self._order: list[str] = []

        # If we haven't tracked order yet, initialize it
        for jid in self._jobs:
            if jid not in self._order:
                self._order.append(jid)

        if not self._order:
            return None

        # Find the highest priority job with FIFO order within same priority
        best_priority = -10**18
        best_job_id = None
        for jid in self._order:
            if jid not in self._jobs:
                continue
            job = self._jobs[jid]
            if job.priority > best_priority:
                best_priority = job.priority
                best_job_id = jid

        if best_job_id is None:
            return None

        job = self._jobs[best_job_id]
        return (job.id, job.data)