import heapq
from dataclasses import dataclass
from typing import Callable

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
        self._jobs: dict[str, Job] = {}
        self._pq: list[tuple[int, int, str]] = []
        self._counter = 0
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        # heapq is a min-heap. To process highest priority first:
        # 1. Negate priority so the largest number becomes the smallest.
        # 2. Use a counter to maintain FIFO order for jobs with the same priority.
        heapq.heappush(self._pq, (-priority, self._counter, job_id))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._pq:
            # Peek at the top of the heap
            _, _, job_id = self._pq[0]
            if job_id in self._jobs:
                return job_id, self._jobs[job_id].data
            else:
                # Remove stale entries from the heap (jobs already processed)
                heapq.heappop(self._pq)
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, _ = self._retry_policy.run(processor, job.data)
        if success:
            self._jobs.pop(job_id)
        return success