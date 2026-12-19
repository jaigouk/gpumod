from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    max_attempts: int = 4

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


@dataclass
class JobQueue:
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    _jobs: list = field(default_factory=list, repr=False)
    _counter: itertools.count = field(default_factory=itertools.count, repr=False)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        seq = next(self._counter)
        heapq.heappush(self._jobs, (-priority, seq, Job(id=job_id, data=data, priority=priority)))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = heapq.heappop(self._jobs)[2]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        index = next((i for i, entry in enumerate(self._jobs) if entry[2].id == job_id), None)
        if index is None:
            return False
        job = self._jobs[index][2]
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        heapq.heapify(self._jobs)
        return success