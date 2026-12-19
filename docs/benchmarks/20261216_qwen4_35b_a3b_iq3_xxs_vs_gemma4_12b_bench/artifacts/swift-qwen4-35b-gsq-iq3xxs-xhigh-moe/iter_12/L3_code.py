from __future__ import annotations

import heapq
from itertools import count
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first; jobs with equal priority are
    returned in FIFO insertion order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # heap entries: (-priority, seq, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq = count()
        self._size = 0

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, payload: dict | None = None, priority: int = 0) -> None:
        """Add a job with the given priority (0 = normal, 1 = high, 2 = critical)."""
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority < 0:
            raise ValueError("priority must be >= 0")
        heapq.heappush(
            self._heap,
            (-priority, next(self._seq), job_id, dict(payload) if payload else {}),
        )
        self._size += 1

    # ------------------------------------------------------------------
    # Dequeue
    # ------------------------------------------------------------------
    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, dict(payload)

    # ------------------------------------------------------------------
    # Introspection / helpers
    # ------------------------------------------------------------------
    def jobs(self) -> list[tuple[str, dict]]:
        """All pending jobs in processing order (does not remove them)."""
        return [(job_id, dict(payload)) for _, _, job_id, payload in sorted(self._heap)]

    def is_empty(self) -> bool:
        return self._size == 0

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"