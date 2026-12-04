"""Composable job queue: :class:`Job`, :class:`RetryPolicy`, :class:`JobQueue`."""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass_placeholder
class Job:  # replaced below by a real dataclass (kept out for clarity)
    pass


from dataclasses import dataclass


@dataclass
class Job:
    """A single unit of queued work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def as_tuple(self) -> Tuple[str, dict]:
        """Return the (id, data) pair handed out by the queue."""
        return self.id, self.data


class RetryPolicy:
    """Bounded retry-with-backoff policy (attempts happen immediately)."""

    def __init__(self, max_attempts: int = 4) -> None:
        max_attempts = int(max_attempts)
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.last_error: Optional[BaseException] = None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.  Never sleeps.
        """
        self.last_error = None
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception as exc:  # retry on any failure
                self.last_error = exc
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue of :class:`Job` objects executed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._pending: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._counter = itertools.count()

    # ------------------------------------------------------------------ accessors

    @property
    def retry_policy(self) -> RetryPolicy:
        """The policy this queue delegates all execution attempts to."""
        return self._retry_policy

    @retry_policy.setter
    def retry_policy(self, policy: RetryPolicy) -> None:
        if not isinstance(policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy instance")
        self._retry_policy = policy

    def __len__(self) -> int:
        return len(self._pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._pending

    def jobs(self) -> Dict[str, Job]:
        """A shallow copy of the currently pending jobs."""
        return dict(self._pending)

    def peek(self) -> Optional[Job]:
        """Return the next job without removing it, or ``None`` if empty."""
        while self._heap:
            _neg_priority, _seq, job_id = self._heap[0]
            job = self._pending.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            return job
        return None

    # ------------------------------------------------------------------ producer

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue ``job_id`` with ``data``; higher ``priority`` runs first."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        job = Job(id=job_id, data=data if data is not None else {}, priority=int(priority))
        self._pending[job_id] = job
        heapq.heappush(self._heap, (-job.priority, next(self._counter), job_id))

    # ------------------------------------------------------------------ consumer

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Dequeue and return ``(id, data)`` of the highest-priority job.

        Ties are broken FIFO.  Returns ``None`` when the queue is empty.
        """
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._pending.pop(job_id, None)
            if job is None:
                continue
            return job.as_tuple()
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` for ``job_id`` under the retry policy.

        Returns ``True`` if any attempt succeeded, ``False`` otherwise (which
        includes the case where ``job_id`` is not pending).
        """
        job = self._pending.pop(job_id, None)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1) if success else attempts
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Convenience helper: process the next job, or ``None`` if empty."""
        item = self.get_next_job()
        if item is None:
            return None
        return self.process_job(item[0], processor)