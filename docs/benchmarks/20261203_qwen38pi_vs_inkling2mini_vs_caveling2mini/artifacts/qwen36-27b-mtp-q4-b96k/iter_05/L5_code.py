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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return True, attempt
            except Exception:
                pass
        return False, self.max_attempts

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._insertion_counter: int = 0
        self._job_order: list[tuple[int, int, str]] = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._job_order.append((priority, -self._insertion_counter, job_id))
        self._insertion_counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._job_order:
            return None
        best = max(self._job_order)
        self._job_order.remove(best)
        job = self._jobs[best[2]]
        return best[2], job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success