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
        return False, self.max_attempts


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._heap = []
        self._retry_policy = RetryPolicy()
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._counter += 1
        heapq.heappush(self._heap, (-job.priority, self._counter, job_id))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id = heapq.heappop(self._heap)
        job = self._jobs.get(job_id)
        if job is None:
            return None
        return (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success