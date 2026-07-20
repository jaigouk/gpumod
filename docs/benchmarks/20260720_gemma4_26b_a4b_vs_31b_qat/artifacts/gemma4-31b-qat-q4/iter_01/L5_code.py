import heapq
from dataclasses import dataclass
from typing import Callable, Any

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.pq = []
        self.counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = job
        # Use -priority for max-heap behavior and self.counter for FIFO
        heapq.heappush(self.pq, (-priority, self.counter, job_id))
        self.counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts

        if success:
            # Remove job from tracking upon successful completion
            if job_id in self.jobs:
                del self.jobs[job_id]

        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self.pq:
            _, _, job_id = heapq.heappop(self.pq)
            job = self.jobs.get(job_id)
            if job:
                return (job.id, job.data)
        return None