from dataclasses import dataclass
from typing import Callable, Tuple, Optional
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

    def run(self, fn: Callable, data: dict) -> Tuple[bool, int]:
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
        self.jobs = []
        self.entry_count = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        # Use negative priority to simulate max-heap behavior with heapq
        # Use entry_count to maintain FIFO order for jobs with equal priority
        heapq.heappush(self.jobs, (-priority, self.entry_count, job))
        self.entry_count += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for _, _, job in self.jobs:
            if job.id == job_id:
                success, _ = self.retry_policy.run(processor, job.data)
                return success
        return False

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self.jobs:
            return None
        _, _, job = heapq.heappop(self.jobs)
        return (job.id, job.data)