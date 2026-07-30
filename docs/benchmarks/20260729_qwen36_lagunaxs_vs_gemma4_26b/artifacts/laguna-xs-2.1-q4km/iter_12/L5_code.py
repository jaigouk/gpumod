import heapq
from dataclasses import dataclass
from typing import Callable, Tuple, Optional

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        success = False
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                success = True
                break
            except Exception:
                pass
        return (success, attempts)

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.counter = 0
        self.queue = []
        heapq.heapify(self.queue)
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = new_job
        heapq.heappush(self.queue, (-priority, self.counter, job_id))
        self.counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        job = self.jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.queue:
            return None
        _, _, job_id = heapq.heappop(self.queue)
        job = self.jobs[job_id]
        return (job.id, job.data)