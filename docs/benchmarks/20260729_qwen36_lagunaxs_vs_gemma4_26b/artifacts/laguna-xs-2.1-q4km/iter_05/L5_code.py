from dataclasses import dataclass
import heapq
from typing import Callable, Optional, Tuple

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
        attempts = 0
        while attempts < self.max_attempts:
            try:
                fn(data)
                return (True, attempts + 1)
            except Exception:
                attempts += 1
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self.jobs_by_id = {}
        self._priority_queue = []
        self._counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs_by_id[job_id] = new_job
        entry = (-priority, self._counter, job_id)
        heapq.heappush(self._priority_queue, entry)
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs_by_id.get(job_id)
        if not job:
            return False
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._priority_queue:
            return None
        _, _, job_id = heapq.heappop(self._priority_queue)
        job = self.jobs_by_id[job_id]
        return (job.id, job.data)