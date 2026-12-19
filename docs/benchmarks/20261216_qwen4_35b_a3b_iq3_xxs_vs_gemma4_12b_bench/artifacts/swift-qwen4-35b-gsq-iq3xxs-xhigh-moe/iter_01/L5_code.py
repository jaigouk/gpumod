"""A composable job queue with retry-with-backoff semantics."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    """Runs a callable, retrying on exceptions without sleeping."""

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
    """Priority queue of jobs, delegating execution to a RetryPolicy."""

    policy: RetryPolicy = field(default_factory=RetryPolicy)
    _heap: list = field(default_factory=list, init=False, repr=False)
    _index: dict = field(default_factory=dict, init=False, repr=False)
    _counter: itertools.count = field(default_factory=itertools.count, init=False, repr=False)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, job))
        self._index[job_id] = job

    def remove_job(self, job_id: str) -> None:
        self._index.pop(job_id, None)
        self._heap = [entry for entry in self._heap if entry[2].id != job_id]
        heapq.heapify(self._heap)

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            _, _, job = heapq.heappop(self._heap)
            if self._index.get(job.id) is job:
                del self._index[job.id]
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._index.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts - 1
        self.remove_job(job_id)
        return success