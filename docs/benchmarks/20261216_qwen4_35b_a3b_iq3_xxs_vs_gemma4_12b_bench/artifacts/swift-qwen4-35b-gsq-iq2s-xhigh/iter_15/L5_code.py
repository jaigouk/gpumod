"""Job queue composed of three classes: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count
from typing import Any, Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no sleeping, backoff omitted)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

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


class JobQueue:
    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy: RetryPolicy = policy if policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._seqs: dict[str, int] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
            job.retries = 0
        seq = next(self._counter)
        self._seqs[job_id] = seq
        heapq.heappush(self._heap, (-priority, seq, job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data={})
            self._jobs[job_id] = job
            seq = next(self._counter)
            self._seqs[job_id] = seq
            heapq.heappush(self._heap, (-job.priority, seq, job_id))
        success, attempts = self.policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        while self._heap:
            neg_priority, seq, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is None or self._seqs.get(job_id) != seq:
                heapq.heappop(self._heap)
                continue
            heapq.heappop(self._heap)
            return job.id, job.data
        return None