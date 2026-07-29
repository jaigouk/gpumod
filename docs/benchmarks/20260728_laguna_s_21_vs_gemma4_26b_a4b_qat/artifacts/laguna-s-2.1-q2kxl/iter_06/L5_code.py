from dataclasses import dataclass
import heapq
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
                if attempts >= self.max_attempts:
                    return (False, attempts)
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        # Use negative priority for higher priority to come first; counter ensures FIFO
        heapq.heappush(self._jobs, (-priority, self._counter, job))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        retry_policy = RetryPolicy()
        # Find the job (simplified linear search for matching job_id)
        target_job = None
        for _, _, job in self._jobs:
            if job.id == job_id:
                target_job = job
                break
        if target_job is None:
            return False
        success, _ = retry_policy.run(processor, target_job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job = heapq.heappop(self._jobs)
        return (job.id, job.data)