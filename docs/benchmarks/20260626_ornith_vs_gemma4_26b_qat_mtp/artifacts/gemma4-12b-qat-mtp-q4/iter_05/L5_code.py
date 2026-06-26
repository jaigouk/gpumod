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

    def run(self, fn: Callable, data: dict) -> tuple[bool, int]:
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
        self.jobs = {}
        self.pq = []
        self.counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(job_id, data, priority)
        self.jobs[job_id] = job
        # Use -priority for max-heap behavior and counter for FIFO
        heapq.heappush(self.pq, (-priority, self.counter, job_id))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.pq:
            return None
        _, _, job_id = heapq.heappop(self.pq)
        job = self.jobs[job_id]
        return (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        policy = RetryPolicy()
        success, _ = policy.run(processor, job.data)

        if success:
            del self.jobs[job_id]

        return success