from dataclasses import dataclass
from typing import Callable, Any
import heapq
from itertools import count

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
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts

class JobQueue:
    def __init__(self, retry_policy: RetryPolicy = None):
        self._jobs = {}
        self._pq = []
        self._counter = count()
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        # Use negative priority for max-heap behavior, counter for FIFO
        heapq.heappush(self._pq, (-priority, next(self._counter), job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        job = self._jobs[job_id]
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if success else attempts

        if success:
            del self._jobs[job_id]

        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._pq:
            _, _, job_id = heapq.heappop(self._pq)
            if job_id in self._jobs:
                job = self._jobs[job_id]
                return job.id, job.data
        return None