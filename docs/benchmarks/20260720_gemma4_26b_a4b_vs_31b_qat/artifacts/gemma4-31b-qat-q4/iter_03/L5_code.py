import heapq
from dataclasses import dataclass
from typing import Callable, Optional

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
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)

class JobQueue:
    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.jobs: dict[str, Job] = {}
        self.queue: list[tuple[int, int, str]] = []
        self.counter = 0
        self.retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = job
        # Priority is negated for max-heap behavior using heapq (min-heap)
        # Counter ensures FIFO for same priority
        heapq.heappush(self.queue, (-priority, self.counter, job_id))
        self.counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts

        if success:
            del self.jobs[job_id]

        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self.queue:
            _, _, job_id = heapq.heappop(self.queue)
            if job_id in self.jobs:
                job = self.jobs.pop(job_id)
                return (job.id, job.data)
        return None