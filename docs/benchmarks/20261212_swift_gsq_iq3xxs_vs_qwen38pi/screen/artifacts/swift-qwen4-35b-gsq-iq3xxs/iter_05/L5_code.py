"""Composable job queue: Job (data) + RetryPolicy (retry logic) + JobQueue (orchestration)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. Retries on any exception, never sleeps."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data: Any = None) -> Tuple[bool, int]:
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
    """Priority queue of Jobs, executed through a composed RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._seq: int = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._seq += 1
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, self._seq, job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            return job.id, job.data
        return None

    def __len__(self) -> int:
        return len(self._jobs)