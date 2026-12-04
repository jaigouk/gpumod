from __future__ import annotations

import itertools
import threading
from typing import Any


class JobQueue:
    """Priority-based job scheduling queue.

    Higher priority jobs are processed before lower priority ones.
    Jobs with the same priority maintain FIFO order.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical
    """

    def __init__(self) -> None:
        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()  # ensures FIFO for equal priorities
        self._lock = threading.Lock()

    def add_job(
        self, job_id: str, data: dict[str, Any], priority: int = 0
    ) -> None:
        """Add a job with an optional priority (default=0)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if not isinstance(priority, int) or priority < 0:
            raise ValueError("priority must be a non-negative integer")

        with self._lock:
            # Sort by (-priority, insertion_order) so that higher priority
            # comes first and equal priorities stay in FIFO order.
            seq = next(self._counter)
            self._queue.append((-priority, seq, job_id, data))
            self._queue.sort()

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority (oldest if tied) job."""
        with self._lock:
            if not self._queue:
                return None
            _, _, job_id, data = self._queue.pop(0)
            return job_id, data

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        with self._lock:
            if not self._queue:
                return None
            _, _, job_id, data = self._queue[0]
            return job_id, data

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    def __bool__(self) -> bool:
        return len(self) > 0

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()