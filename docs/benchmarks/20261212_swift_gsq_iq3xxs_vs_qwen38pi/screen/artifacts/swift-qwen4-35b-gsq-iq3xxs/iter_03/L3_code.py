from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical

    Higher priority jobs are returned before lower priority jobs.
    Jobs with equal priority are returned in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MAX_PRIORITY = 2

    def __init__(self, maxsize: Optional[int] = None) -> None:
        self._heap: list[tuple[int, int, int, str, dict]] = []
        self._lock = threading.Lock()
        self._counter = itertools.count()          # tie-breaker -> FIFO
        self._jobs: dict[str, dict] = {}           # job_id -> payload
        self._maxsize = maxsize

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: dict,
        priority: int = 0,
    ) -> str:
        """Enqueue a job with an optional priority (default 0).

        Out-of-range priorities are clamped to [0, MAX_PRIORITY].
        Returns the job_id.
        """
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")

        priority = max(self.NORMAL, min(self.MAX_PRIORITY, priority))

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if self._maxsize is not None and len(self._jobs) >= self._maxsize:
                raise OverflowError("job queue is full")

            seq = next(self._counter)
            # (-priority, seq) -> highest priority first, FIFO within a level
            heapq.heappush(self._heap, (-priority, seq, 0, job_id, payload))
            self._jobs[job_id] = payload
            return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Pop and return the highest priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None

            _neg_priority, _seq, _dup, job_id, payload = heapq.heappop(self._heap)
            self._jobs.pop(job_id, None)
            return job_id, payload

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _neg_priority, _seq, _dup, job_id, payload = self._heap[0]
            return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        """Cancel a queued job. True if it was present."""
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs.pop(job_id)
            self._heap = [
                entry for entry in self._heap if entry[3] != job_id
            ]
            heapq.heapify(self._heap)
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __repr__(self) -> str:
        with self._lock:
            return f"JobQueue(size={len(self._jobs)})"