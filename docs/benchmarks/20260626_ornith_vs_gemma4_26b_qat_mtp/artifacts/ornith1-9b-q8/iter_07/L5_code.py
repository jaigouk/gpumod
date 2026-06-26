from dataclasses import dataclass
from typing import Callable
import heapq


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
                pass
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[tuple[int, int, Job]] = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._jobs, (-priority, self._counter, job))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for _, _, job in self._jobs:
            if job.id == job_id:
                policy = RetryPolicy()
                return policy.run(processor, job.data)[0]
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job = heapq.heappop(self._jobs)
        return (job.id, job.data)