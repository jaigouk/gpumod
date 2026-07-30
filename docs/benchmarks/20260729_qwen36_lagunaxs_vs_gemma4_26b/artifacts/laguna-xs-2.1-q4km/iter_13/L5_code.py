from dataclasses import dataclass
from typing import Callable, Optional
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
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                pass
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0
        self._jobs = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(job_id, data, priority=priority)
        self._jobs[job_id] = new_job
        entry = (-priority, self._counter, job_id)
        heapq.heappush(self._heap, entry)
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False
        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        _, _, job_id = entry
        job = self._jobs.get(job_id)
        if not job:
            return None
        return (job.id, job.data)