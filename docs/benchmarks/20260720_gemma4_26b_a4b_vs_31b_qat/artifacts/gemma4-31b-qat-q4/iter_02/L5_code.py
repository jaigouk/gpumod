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
        while attempts_made < self.max_attempts:
            attempts_made += 1
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.queue = []
        self.counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = job
        # heapq is a min-heap; use -priority for max-priority and counter for FIFO
        heapq.heappush(self.queue, (-priority, self.counter, job_id))
        self.counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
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