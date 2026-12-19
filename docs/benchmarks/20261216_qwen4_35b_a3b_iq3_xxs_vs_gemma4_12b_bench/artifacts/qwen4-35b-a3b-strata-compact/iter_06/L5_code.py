from __future__ import annotations

import heapq
import itertools
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple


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
        """Call fn(data), retrying on any exception until it succeeds or
        max_attempts have been made. No sleeping. Returns (success, attempts)."""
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
    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: list = []
        self._counter = itertools.count()
        self._lock = threading.RLock()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        with self._lock:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
            heapq.heappush(self._heap, (-priority, next(self._counter), job))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as (id, data).
        FIFO order within the same priority; None if the queue is empty."""
        with self._lock:
            while self._heap:
                _, _, job = heapq.heappop(self._heap)
                current = self._jobs.get(job.id)
                if current is None or current is not job:
                    continue  # stale entry (superseded by a later add_job)
                del self._jobs[job.id]
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run a job's data through `processor`, delegating all retry logic
        to the composed RetryPolicy. Returns True on success."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False

        success, attempts = self._retry_policy.run(processor, job.data)

        with self._lock:
            job.retries = attempts
        return success

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def is_empty(self) -> bool:
        return len(self) == 0