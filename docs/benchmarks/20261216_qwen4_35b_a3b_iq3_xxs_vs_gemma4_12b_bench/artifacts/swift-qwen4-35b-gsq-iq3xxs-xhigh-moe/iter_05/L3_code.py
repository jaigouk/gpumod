from __future__ import annotations

import heapq
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first; equal-priority jobs stay FIFO.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    def __init__(self) -> None:
        # entries: (-priority, insertion_seq, job_id, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter: int = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict[str, Any] | None = None,
                priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` values are processed first."""
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        heapq.heappush(self._heap, (-priority, self._counter, job_id,
                                    dict(payload) if payload else {}))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._counter = 0

    def drain(self) -> list[tuple[str, dict]]:
        """Remove every job in processing order."""
        return [self.get_next_job() for _ in range(len(self._heap))]

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self._heap)}>"