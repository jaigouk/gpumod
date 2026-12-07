from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple

NORMAL: int = 0
HIGH: int = 1
CRITICAL: int = 2

Job = Tuple[str, Dict[str, Any]]


class JobQueue:
    """Priority-based job queue.

    Priority 2 (critical) is served before 1 (high), which is served before
    0 (normal).  Jobs of equal priority are served in FIFO order.
    """

    __slots__ = ("_heap", "_counter", "_size")

    def __init__(self, jobs: Optional[list[tuple[str, dict, int]]] = None) -> None:
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter: Iterator[int] = itertools.count()
        self._size: int = 0
        if jobs:
            for job in jobs:
                job_id, data, priority = job
                self.add_job(job_id, data, priority)

    # ------------------------------------------------------------------
    # mutation
    # ------------------------------------------------------------------
    def add_job(
        self,
        job_id: str,
        data: Optional[Dict[str, Any]] = None,
        priority: int = NORMAL,
    ) -> None:
        """Enqueue ``job_id`` with payload ``data`` at ``priority`` (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        try:
            priority = int(priority)
        except (TypeError, ValueError):
            raise TypeError(
                f"priority must be an int, got {type(priority).__name__}"
            ) from None
        if priority < NORMAL:
            raise ValueError(f"priority must be >= {NORMAL}, got {priority}")
        if data is not None and not isinstance(data, dict):
            raise TypeError(f"data must be a dict, got {type(data).__name__}")

        # -priority -> max-heap by priority; counter -> FIFO within a priority.
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data or {}))
        self._size += 1

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest priority job as (job_id, data), or None."""
        if not self._heap:
            return None
        self._size -= 1
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    # ------------------------------------------------------------------
    # inspection
    # ------------------------------------------------------------------
    def peek(self) -> Optional[Job]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def __iter__(self) -> Iterator[Job]:
        """Iterate in scheduling order without consuming the queue."""
        ordered = sorted(self._heap, key=lambda entry: (entry[0], entry[1]))
        for _, _, job_id, data in ordered:
            yield job_id, data

    def __repr__(self) -> str:
        return f"{type(self).__name__}(pending={self._size})"