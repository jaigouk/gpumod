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
        success = False
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                success = True
                break
            except Exception:
                continue
        return (success, attempts)


class JobQueue:
    def __init__(self):
        self._heap = []
        self._jobs_data = {}
        self._counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        entry = (-priority, self._counter, job_id)
        heapq.heappush(self._heap, entry)
        self._jobs_data[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs_data[job_id]
        success, _ = self.retry_policy.run(processor, data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        job_id = entry[2]
        return (job_id, self._jobs_data[job_id])