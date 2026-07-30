import heapq
from dataclasses import dataclass
from typing import Callable, Tuple

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int =4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable[[dict], any], data: dict) -> Tuple[bool, int]:
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except:
                continue
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.heap = []
        self.counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int =0):
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = new_job
        self.counter +=1
        heapq.heappush(self.heap, (-new_job.priority, self.counter, job_id))

    def process_job(self, job_id: str, processor: Callable[[dict], any]) -> bool:
        if job_id not in self.jobs:
            return False
        job = self.jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self.heap:
            return None
        negated_prio, cnt, job_id = heapq.heappop(self.heap)
        job = self.jobs[job_id]
        return (job.id, job.data)