import heapq
from dataclasses import dataclass
from typing import Callable, Tuple, Optional, Dict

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
        self.jobs: Dict[str, Job] = {}
        self.heap: list[Tuple[int, int, str]] = []
        self.counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = job
        # Use -priority for max-heap behavior and counter for FIFO
        heapq.heappush(self.heap, (-priority, self.counter, job_id))
        self.counter += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.heap:
            return None
        _, _, job_id = heapq.heappop(self.heap)
        job = self.jobs.get(job_id)
        return (job_id, job.data) if job else None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        success, _ = self.retry_policy.run(processor, job.data)

        # Remove from internal registry once processing is attempted
        if job_id in self.jobs:
            del self.jobs[job_id]

        return success