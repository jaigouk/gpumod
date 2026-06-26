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
        self._queue = []
        self._counter = 0
        self._jobs = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        self._jobs[job_id] = data
        heapq.heappush(self._queue, (-priority, self._counter, job_id, data))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        data = self._jobs[job_id]
        policy = RetryPolicy()
        success, _ = policy.run(processor, data)
        if success:
            del self._jobs[job_id]
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._queue:
            neg_pri, counter, job_id, data = heapq.heappop(self._queue)
            if job_id in self._jobs:
                return (job_id, data)
        return None