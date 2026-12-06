"""Composable job queue: Job (data), RetryPolicy (retry), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Job:
    """A unit of work tracked by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable with a bounded number of attempts.

    Composable: any component that needs resilience takes a RetryPolicy
    instance instead of implementing its own retry loop.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``. Retries are immediate; this
        policy deliberately does not sleep so it stays deterministic and testable.
        """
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
    """Priority queue of Jobs, executed through an injected RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        # Negative priority keeps the heap max-first on priority.
        self._heap: list[tuple[int, int, str]] = []
        self._counter = 0

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. FIFO order is preserved within a priority level."""
        if job_id in self._jobs:
            raise ValueError(f"duplicate job id: {job_id!r}")
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._counter += 1
        heapq.heappush(self._heap, (-priority, self._counter, job_id))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return ``(id, data)`` of the highest-priority job, removing it from the queue."""
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` under the retry policy.

        Returns True if the processor eventually succeeded.
        """
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs