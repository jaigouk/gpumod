"""A small, composable job queue with retry-with-backoff support.

Only the Python standard library is used.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class Job:
    """A single unit of work handled by :class:`JobQueue`."""

    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff strategy.

    Calls ``fn(data)`` and retries on any exception until it succeeds or
    ``max_attempts`` has been reached.  Backoff delays are computed but never
    actually slept, so retries are instantaneous.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def backoff_delay(self, attempt: int) -> float:
        """Exponential backoff for a 1-based ``attempt`` (never slept)."""
        if attempt <= 0:
            return 0.0
        return float(2 ** (attempt - 1))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Run ``fn(data)`` with retries.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
                self.backoff_delay(attempts)  # computed, intentionally not slept
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of :class:`Job` objects driven by a :class:`RetryPolicy`.

    Higher ``priority`` values are processed first; jobs sharing a priority are
    returned in FIFO (insertion) order.
    """

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: list[Tuple[int, int, str]] = []
        self._counter = itertools.count()
        self.processed: list[str] = []

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add (or replace) a job in the queue."""
        job = Job(id=job_id, data=dict(data) if data is not None else {}, priority=int(priority))
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-job.priority, next(self._counter), job_id))

    def get_job(self, job_id: str) -> Optional[Job]:
        """Return the :class:`Job` stored under ``job_id``, if any."""
        return self._jobs.get(job_id)

    def get_next_job(self, remove: bool = False) -> Tuple[str, dict] | None:
        """Return the ``(id, data)`` of the highest-priority pending job.

        Jobs are not removed unless ``remove=True``; :meth:`process_job` looks
        jobs up by id, so peeking keeps the queue usable.
        """
        job = self._peek_job()
        if job is None:
            return None
        if remove:
            self._jobs.pop(job.id, None)
        return job.id, job.data

    def pop_next_job(self) -> Tuple[str, dict] | None:
        """Dequeues and returns the next job's ``(id, data)``."""
        return self.get_next_job(remove=True)

    def remove_job(self, job_id: str) -> bool:
        """Drop a job from the queue. Returns ``True`` if it existed."""
        return self._jobs.pop(job_id, None) is not None

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` for ``job_id`` via the retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            self.processed.append(job_id)
        return success

    def process_next(self, processor: Callable) -> Tuple[str, bool] | None:
        """Pop and process the next job. Returns ``(job_id, success)`` or ``None``."""
        nxt = self.pop_next_job()
        if nxt is None:
            return None
        job_id, _data = nxt
        return job_id, self.process_job(job_id, processor)

    def process_all(self, processor: Callable) -> Dict[str, bool]:
        """Process every pending job, draining the queue."""
        results: Dict[str, bool] = {}
        while self._jobs:
            nxt = self.pop_next_job()
            if nxt is None:
                break
            job_id, _data = nxt
            results[job_id] = self.process_job(job_id, processor)
        return results

    # -------------------------------------------------------------- internals

    def _peek_job(self) -> Job | None:
        heap = self._heap
        while heap:
            neg_priority, _seq, job_id = heap[0]
            job = self._jobs.get(job_id)
            if job is None or job.priority != -neg_priority or job.id != job_id:
                heapq.heappop(heap)  # stale entry from a replaced job
                continue
            return job
        return None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(pending={len(self._jobs)})"


__all__ = ["Job", "RetryPolicy", "JobQueue"]