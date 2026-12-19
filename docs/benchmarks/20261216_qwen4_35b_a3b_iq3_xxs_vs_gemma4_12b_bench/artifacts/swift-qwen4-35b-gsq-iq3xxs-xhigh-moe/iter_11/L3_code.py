from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical

    Higher priority jobs are processed first; jobs with equal priority
    are processed in FIFO (insertion) order.
    """

    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate_priority(self, priority: int) -> int:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < self.MIN_PRIORITY or priority > self.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between {self.MIN_PRIORITY} and {self.MAX_PRIORITY}"
            )
        return priority

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        """Enqueue a job with the given priority (0=Normal, 1=High, 2=Critical)."""
        self._validate_priority(priority)
        if not isinstance(name, str):
            raise TypeError(f"job name must be a str, got {type(name).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")

        seq = next(self._counter)
        # Higher priority first (-priority), then FIFO order (seq).
        heapq.heappush(self._heap, (-priority, seq, name, payload))
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, name, payload = heapq.heappop(self._heap)
        self._size -= 1
        return name, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, name, payload = self._heap[0]
        return name, payload

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def __bool__(self) -> bool:
        return self._size > 0

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)