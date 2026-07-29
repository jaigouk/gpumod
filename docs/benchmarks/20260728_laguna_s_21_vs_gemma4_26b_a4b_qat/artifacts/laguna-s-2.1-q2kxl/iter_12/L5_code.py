from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
from collections import deque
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

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts_made = 0
        while attempts_made < self.max_attempts:
            try:
                fn(data)
                return True, attempts_made + 1
            except Exception:
                attempts_made += 1
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self._queue: List[Tuple[int, int, str]] = []
        self._jobs: Dict[str, Job] = {}
        self._counter: int = 0  # For FIFO ordering within same priority

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._queue, (-priority, self._counter, job_id))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        job = self._jobs[job_id]
        retry_policy = RetryPolicy(max_attempts=job.retries + 1)
        success, _ = retry_policy.run(processor, job.data)

        if success:
            del self._jobs[job_id]
            return True
        return False

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._queue:
            _, _, job_id = heapq.heappop(self._queue)
            job = self._jobs.get(job_id)
            if job:
                del self._jobs[job_id]
                return (job.id, job.data)
        return None