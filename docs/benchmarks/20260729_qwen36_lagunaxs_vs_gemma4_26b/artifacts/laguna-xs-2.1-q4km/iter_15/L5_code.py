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
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self.entry_count = 0
        self.heap = []
        self.job_map = {}
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(job_id, data, priority)
        self.job_map[job_id] = new_job
        entry = (-priority, self.entry_count, new_job)
        heapq.heappush(self.heap, entry)
        self.entry_count += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.job_map.get(job_id)
        if not job:
            return False
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.heap:
            return None
        entry = heapq.heappop(self.heap)
        (prior, cnt, job) = entry
        return (job.id, job.data)