import heapq
from dataclasses import dataclass
from typing import Callable, tuple, Optional

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable[[dict], Any], data: dict) -> tuple[bool, int]:
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                pass
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.heap = []
        self.counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(job_id, data, priority)
        self.jobs[job_id] = new_job
        heap_entry = (-priority, self.counter, job_id)
        heapq.heappush(self.heap, heap_entry)
        self.counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        job = self.jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self.heap:
            return None
        neg_prio, cnt, job_id = heapq.heappop(self.heap)
        job = self.jobs[job_id]
        return (job.id, job.data)