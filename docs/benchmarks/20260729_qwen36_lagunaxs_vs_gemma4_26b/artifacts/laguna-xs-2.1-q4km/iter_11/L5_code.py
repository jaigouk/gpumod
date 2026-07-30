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

    def run(self, fn: Callable[[dict], None], data) -> tuple[bool, int]:
        attempts = 1
        while attempts <= self.max_attempts:
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                attempts += 1
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._heap = []
        self._counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(job_id, data, priority)
        self._jobs[job_id] = new_job
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable[[dict], None]) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, __, job_id = heapq.heappop(self._heap)
        job = self._jobs[job_id]
        return (job.id, job.data)