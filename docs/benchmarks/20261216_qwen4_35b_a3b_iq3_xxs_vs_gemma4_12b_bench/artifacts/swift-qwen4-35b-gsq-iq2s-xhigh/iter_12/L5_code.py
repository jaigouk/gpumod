from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Tuple


@dataclass
class Job:
    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._retry_policy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    def get_next_job(self) -> Tuple[str, dict] | None:
        while self._heap:
            _, _, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            heapq.heappop(self._heap)
            del self._jobs[job_id]
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        return success