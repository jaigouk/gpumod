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

    Higher priority jobs are returned first; jobs with equal priority
    are returned in FIFO order.
    """

    PRIORITIES: dict[str, int] = {
        "normal": 0,
        "high": 1,
        "critical": 2,
    }

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(threading.RLock())

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any],
        priority: int = 0,
    ) -> None:
        """Add a job with an optional priority (default 0)."""
        priority = self._normalize_priority(priority)
        with self._lock:
            heapq.heappush(
                self._heap,
                (-priority, next(self._counter), len(self._heap) + 1, job_id, payload),
            )
            self._not_empty.notify()

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        with self._lock:
            if not self._heap:
                return None
            _, _, _, job_id, payload = heapq.heappop(self._heap)
            return job_id, payload

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, _, job_id, payload = self._heap[0]
            return job_id, payload

    def get_next_job_blocking(self, timeout: float | None = None) -> tuple[str, dict] | None:
        with self._lock:
            return self._not_empty.wait_for(lambda: bool(self._heap), timeout=timeout) and self.get_next_job()

    def remove_job(self, job_id: str) -> bool:
        """Remove a job by id. Returns True if it was found and removed."""
        with self._lock:
            for index, entry in enumerate(self._heap):
                if entry[3] == job_id:
                    heapq.heappop(self._heap)
                    if index < len(self._heap):
                        heapq.heapify(self._heap)
                    return True
            return False

    def priority_of(self, job_id: str) -> int | None:
        with self._lock:
            for entry in self._heap:
                if entry[3] == job_id:
                    return -entry[0]
            return None

    def jobs_by_priority(self, priority: int) -> list[tuple[str, dict]]:
        priority = self._normalize_priority(priority)
        with self._lock:
            return [
                (entry[3], entry[4])
                for entry in sorted(self._heap, key=lambda e: (-e[0], e[1]))
                if -entry[0] == priority
            ]

    def drain(self) -> list[tuple[str, dict]]:
        """Remove and return all jobs in processing order."""
        with self._lock:
            jobs = [self.get_next_job() for _ in range(len(self._heap))]
            return [job for job in jobs if job is not None]

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def __bool__(self) -> bool:
        return not self.is_empty()

    def __iter__(self):
        return iter(self.drain())

    def __repr__(self) -> str:  # pragma: no cover
        with self._lock:
            return f"<JobQueue size={len(self._heap)}>"

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_priority(priority: int) -> int:
        try:
            value = int(priority)
        except (TypeError, ValueError):
            raise TypeError(f"priority must be an int, got {priority!r}") from None
        if value < 0:
            raise ValueError("priority must be >= 0")
        return value