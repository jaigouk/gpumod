from dataclasses import dataclass
from typing import Any, Callable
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
            try:
                fn(data)
                return True, attempts + 1
            except Exception:
                attempts += 1
        return False, attempts


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (priority, self._counter, job))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for _, _, job in self._heap:
            if job.id == job_id:
                policy = RetryPolicy()
                success, _ = policy.run(processor, job.data)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        priority, _, job = heapq.heappop(self._heap)
        return job.id, job.data