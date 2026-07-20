from dataclasses import dataclass
from typing import Callable, Optional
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

    def run(self, fn: Callable, data) -> tuple[bool, int]:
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
    def __init__(self):
        self._heap = []
        self._jobs_map = {}
        self._counter = 0
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs_map[job_id] = job
        # Use -priority for max-heap behavior, self._counter for FIFO within same priority
        heapq.heappush(self._heap, (-priority, self._counter, job))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        while self._heap:
            _, _, job = heapq.heappop(self._heap)
            if job.id in self._jobs_map:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs_map.get(job_id)
        if not job:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts

        if success:
            del self._jobs_map[job_id]
            return True
        return False