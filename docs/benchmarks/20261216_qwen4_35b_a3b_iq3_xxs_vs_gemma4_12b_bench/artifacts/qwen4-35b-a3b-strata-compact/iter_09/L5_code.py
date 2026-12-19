"""Composable job queue.

Three small, independent pieces that work together:

* ``Job``         -- the unit of work (plain data).
* ``RetryPolicy`` -- retry-with-backoff execution strategy (no sleeping).
* ``JobQueue``    -- prioritised, FIFO-stable ordering that *uses* a
  ``RetryPolicy`` rather than re-implementing retry logic.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of queued work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def snapshot(self) -> Tuple[str, dict]:
        """Public, read-only view used by the queue: ``(id, data)``."""
        return self.id, self.data


class RetryPolicy:
    """Execute a callable with bounded retries on any exception.

    Retries happen immediately (backoff scheduling is intentionally not
    slept on), so ``run`` never blocks for timing reasons.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)`` up to ``max_attempts`` times.

        Returns:
            ``(success, attempts_made)`` -- ``attempts_made`` is the number
            of invocations that were actually attempted.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue  # retry immediately, no sleep
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        # Heap entries: (-priority, sequence, job_id) -> highest priority first,
        # FIFO within a priority via the monotonic sequence number.
        self._heap: list[tuple[int, int, str]] = []
        self._sequence = itertools.count()
        self._lock = threading.RLock()

    # -- enqueue -----------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue ``job_id``; re-adding an id replaces the pending job."""
        job = Job(id=job_id, data=data, priority=priority)
        with self._lock:
            self._jobs[job_id] = job
            heapq.heappush(self._heap, (-priority, next(self._sequence), job_id))

    # -- dequeue -----------------------------------------------------------
    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as ``(id, data)``.

        Jobs sharing a priority are returned in insertion (FIFO) order.
        Returns ``None`` when the queue is empty.
        """
        with self._lock:
            while self._heap:
                _, _, job_id = heapq.heappop(self._heap)
                job = self._jobs.pop(job_id, None)
                if job is not None:
                    return job.snapshot()
            return None

    # -- execution ---------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(data)`` for ``job_id`` under the retry policy."""
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    # -- introspection -----------------------------------------------------
    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def pending(self) -> list[Job]:
        """Pending jobs ordered by the same rules as :meth:`get_next_job`."""
        with self._lock:
            order = sorted(self._heap)
            return [self._jobs[job_id] for _, _, job_id in order if job_id in self._jobs]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(pending={len(self)}, policy={self.retry_policy!r})"