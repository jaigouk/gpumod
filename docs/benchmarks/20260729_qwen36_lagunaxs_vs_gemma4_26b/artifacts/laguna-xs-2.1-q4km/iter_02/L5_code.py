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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except:
                pass
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._queue = []
        self._job_map = {}
        self._counter = 0
        self._retry_policy = RetryPolicy()
    
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(job_id, data, priority=priority)
        entry = (-priority, self._counter, job)
        heapq.heappush(self._queue, entry)
        self._job_map[job_id] = job
        self._counter += 1
    
    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._job_map:
            return False
        job = self._job_map[job_id]
        success, _ = self._retry_policy.run(processor, job.data)
        return success
    
    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._queue:
            return None
        entry = heapq.heappop(self._queue)
        _, _, job = entry
        return (job.id, job.data)