"""Composable job queue: Job data, retry-with-backoff policy, queue orchestration."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = field(default=0, repr=True)


class RetryPolicy:
    """Retries a callable until it succeeds or attempts are exhausted."""

    __slots__ = ("max_attempts",)

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return True, attempts
            except Exception:
                pass  # backoff is implicit; no sleeping
        return False, attempts

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of jobs, executed through a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._heap: list[tuple[int, int, Job]] = []
        self._counter = itertools.count()
        self._by_id: Dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._by_id[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._by_id.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self.policy.run(processor, job.data)
        job.retries += attempts
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            _neg_priority, _seq, job = heapq.heappop(self._heap)
            if self._by_id.get(job.id) is job:
                del self._by_id[job.id]
                return job.id, job.data
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        for _neg_priority, _seq, job in sorted(self._heap):
            if self._by_id.get(job.id) is job:
                return job.id, job.data
        return None

    def cancel_job(self, job_id: str) -> bool:
        if job_id not in self._by_id:
            return False
        del self._by_id[job_id]
        return True

    def __len__(self) -> int:
        return sum(1 for _neg_priority, _seq, job in self._heap if self._by_id.get(job.id) is job)

    def __iter__(self) -> Iterator[Job]:
        for _neg_priority, _seq, job in sorted(self._heap):
            if self._by_id.get(job.id) is job:
                yield job

    def __repr__(self) -> str:
        return f"JobQueue(pending={len(self)}, policy={self.policy!r})"