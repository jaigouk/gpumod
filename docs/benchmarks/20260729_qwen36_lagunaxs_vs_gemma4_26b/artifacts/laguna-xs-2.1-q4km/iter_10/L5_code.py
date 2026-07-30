from dataclasses import dataclass
import heapq
import itertools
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

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                pass
        return (False, attempts)

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self._queue = []
        self._counter = itertools.count()
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(job_id, data, priority=priority)
        c = next(self._counter)
        heapq.heappush(self._queue, (-priority, c, new_job.id))
        self.jobs[new_job.id] = new_job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        job = self.jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        top_entry = self._queue[0]
        current_id = top_entry[2]
        return (current_id, self.jobs[current_id].data)