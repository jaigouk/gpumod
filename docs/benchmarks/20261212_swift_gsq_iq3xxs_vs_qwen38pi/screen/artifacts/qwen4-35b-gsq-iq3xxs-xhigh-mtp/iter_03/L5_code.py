"""Composable job queue: Job (data), RetryPolicy (retry-with-backoff), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries ``fn(data)`` until it succeeds or ``max_attempts`` is reached.

    No sleeping is performed; attempts happen back-to-back.
    """

    __slots__ = ("max_attempts",)

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any = None) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        limit = max(0, self.max_attempts)
        while attempts < limit:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of jobs that delegates all retry handling to a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy: RetryPolicy = policy if policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []  # (-priority, seq, job_id)
        self._versions: Dict[str, int] = {}
        self._counter = 0

    # --- producers ---------------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; re-adding the same id replaces the queued job."""
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._counter += 1
        self._versions[job_id] = self._counter
        heapq.heappush(self._heap, (-priority, self._counter, job_id))

    # --- consumers ---------------------------------------------------------

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as ``(id, data)`` (FIFO within a priority)."""
        while self._heap:
            _, seq, job_id = heapq.heappop(self._heap)
            job = self._take(job_id)
            if job is None or self._versions.get(job_id) != seq:
                continue
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Dequeue ``job_id`` and run ``processor(data)`` through the RetryPolicy."""
        job = self._take(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        return success

    # --- introspection / housekeeping --------------------------------------

    def _take(self, job_id: str) -> Optional[Job]:
        job = self._jobs.pop(job_id, None)
        self._versions.pop(job_id, None)
        return job

    @property
    def size(self) -> int:
        return len(self._jobs)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def clear(self) -> None:
        self._jobs.clear()
        self._versions.clear()
        self._heap.clear()

    def __repr__(self) -> str:
        return f"JobQueue(size={self.size}, policy={self.policy!r})"