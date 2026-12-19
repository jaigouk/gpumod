"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no actual sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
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
    """Priority queue (FIFO within a priority) that processes Jobs via a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._counter = 0

    # -- enqueue -------------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    # -- dequeue -------------------------------------------------------------
    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    # -- processing ----------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.pop(job_id, None)
        data = job.data if job is not None else {}
        success, attempts = self.retry_policy.run(processor, data)
        if job is not None:
            job.retries = attempts
        return success

    # -- introspection -------------------------------------------------------
    def __len__(self) -> int:
        return len(self._jobs)

    @property
    def jobs(self) -> Dict[str, Job]:
        return dict(self._jobs)