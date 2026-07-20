from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional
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

    def run(self, fn: Callable, data: dict) -> Tuple[bool, int]:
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
        self._jobs: Dict[str, Job] = {}
        self._queue: List[Tuple[int, int, str]] = []
        self._counter = count()
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        # Min-heap handles priority; -priority for highest first, 
        # next(self._counter) for FIFO within same priority.
        heapq.heappush(self._queue, (-priority, next(self._counter), job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._queue:
            _, _, job_id = heapq.heappop(self._queue)
            if job_id in self._jobs:
                job = self._jobs[job_id]
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts

        if success:
            del self._jobs[job_id]

        return success