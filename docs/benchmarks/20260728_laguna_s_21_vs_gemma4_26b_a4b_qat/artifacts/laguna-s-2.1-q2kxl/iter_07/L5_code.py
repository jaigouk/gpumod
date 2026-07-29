from dataclasses import dataclass
import heapq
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

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            try:
                fn(data)
                return (True, attempts + 1)
            except Exception:
                attempts += 1
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0
        self.jobs = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self.jobs:
            self.counter += 1
            heapq.heappush(self._heap, (priority, self._counter, job_id))
            self.jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        retry_policy = RetryPolicy()
        success, _ = retry_policy.run(processor, self.jobs[job_id].data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            if job_id in self.jobs:
                job = self.jobs.pop(job_id)
                return (job.id, job.data)
        return None