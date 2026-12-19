"""Composable job queue built from three small classes."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A unit of work carried through the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff (without actually sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def backoff(self, attempt: int) -> float:
        """Backoff that *would* be slept for before the next attempt."""
        return float(2 ** max(0, attempt - 1)) / 100.0

    def run(self, fn: Callable[[dict], Any], data: dict) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


@dataclass
class JobQueue:
    """Priority + FIFO job queue that composes a RetryPolicy."""

    policy: RetryPolicy = field(default_factory=lambda: RetryPolicy(4))
    _jobs: dict = field(default_factory=dict, repr=False)
    _heap: list = field(default_factory=list, repr=False)
    _seq: int = field(default=0, repr=False)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            self._seq += 1
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
        heapq.heappush(self._heap, (-job.priority, self._seq, job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            self._jobs.pop(job_id, None)
            self._heap = [
                entry for entry in self._heap if entry[2] != job_id
            ]
            heapq.heapify(self._heap)
        return success

    def __len__(self) -> int:
        return len(self._jobs)