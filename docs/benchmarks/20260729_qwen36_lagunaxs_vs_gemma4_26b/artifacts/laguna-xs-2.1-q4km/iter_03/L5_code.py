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
    def __init__(self, max_attempts: int =4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        for attempt in range(1, self.max_attempts +1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                pass
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0
        self._jobs = {}

    def add_job(self, job_id: str, data: dict, priority: int=0) -> None:
        job = Job(job_id, data, priority=priority)
        entry = (-job.priority, self._counter, job)
        heapq.heappush(self._heap, entry)
        self._counter += 1
        self._jobs[job_id] = job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        _, _, job = entry
        return (job.id, job.data)