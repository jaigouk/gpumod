"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no actual sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    break
                continue
            else:
                return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue of Jobs, processed through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._seq = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is not None:
            job.data = data
            job.priority = priority
            job.retries = 0
        else:
            job = Job(id=job_id, data=data, priority=priority, retries=0)
            self._jobs[job_id] = job
        self._seq += 1
        heapq.heappush(self._heap, (job.priority, self._seq, job_id))

    def __len__(self) -> int:
        return len(self._jobs)

    def _pop_highest(self) -> Optional[Job]:
        while self._heap:
            priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            if job.priority != priority:
                # stale entry: requeue with updated priority
                self._seq += 1
                heapq.heappush(self._heap, (job.priority, self._seq, job_id))
                continue
            del self._jobs[job_id]
            return job
        return None

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        job = self._pop_highest()
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if not success else 0
        if success:
            self._jobs.pop(job_id, None)
            self._heap = [
                entry for entry in self._heap
                if entry[2] in self._jobs and entry[2] != job_id
            ]
            heapq.heapify(self._heap)
        return success