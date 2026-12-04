from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    """A priority-based job queue where higher priority jobs are processed first."""

    def __init__(self) -> None:
        # Each entry is (priority, insertion_order, job_name, job_data)
        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()  # ensures FIFO for same priority

    def add_job(self, name: str, data: dict[str, Any], *, priority: int = 0) -> None:
        """Add a job with an optional priority (higher number = higher priority)."""
        if priority < 0:
            raise ValueError(f"Priority must be non-negative, got {priority}")
        order = next(self._counter)
        self._queue.append((priority, order, name, data))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority job (FIFO among equal priorities)."""
        if not self._queue:
            return None

        # Find index of the best job: highest priority, then lowest insertion order
        best_idx = min(range(len(self._queue)), key=lambda i: (-self._queue[i][0], self._queue[i][1]))
        _, _, name, data = self._queue.pop(best_idx)
        return name, data

    def __len__(self) -> int:
        return len(self._queue)

    def __bool__(self) -> bool:
        return bool(self._queue)

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        if not self._queue:
            return None
        best_idx = min(range(len(self._queue)), key=lambda i: (-self._queue[i][0], self._queue[i][1]))
        _, _, name, data = self._queue[best_idx]
        return name, data

    def clear(self) -> None:
        """Remove all jobs from the queue."""
        self._queue.clear()