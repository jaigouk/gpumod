from dataclasses import dataclass, field
import heapq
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
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
        return False, attempts


class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0
        self._jobs = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._queue, (-priority, self._counter, job_id))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        retry_policy = RetryPolicy()
        success, attempts = retry_policy.run(processor, self._jobs[job_id].data)
        self._jobs[job_id].retries = attempts - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        while self._queue:
            _, _, job_id = heapq.heappop(self._queue)
            if job_id in self._jobs:
                job = self._jobs[job_id]
                return job.id, job.data
        return None