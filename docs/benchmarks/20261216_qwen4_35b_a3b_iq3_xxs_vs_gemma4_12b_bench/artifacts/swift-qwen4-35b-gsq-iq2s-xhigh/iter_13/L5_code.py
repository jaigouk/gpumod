"""Composable job queue: Job, RetryPolicy, JobQueue."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    max_attempts: int = 4

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                pass
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict = {}
        self._heap: list = []
        self._counter = count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heappush(self._heap, (-priority, next(self._counter), job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            _, _, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is None:
                heappop(self._heap)
                continue
            heappop(self._heap)
            del self._jobs[job_id]
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        del self._jobs[job_id]
        return success