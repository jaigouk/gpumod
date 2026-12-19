from __future__ import annotations

import heapq
import itertools
from typing import Any, Iterator

PRIORITY_NORMAL: int = 0
PRIORITY_HIGH: int = 1
PRIORITY_CRITICAL: int = 2


class JobQueue:
    """Priority queue: higher priority first, FIFO within the same priority."""

    __slots__ = ("_heap", "_counter", "_total_added")

    def __init__(self) -> None:
        # heap entries: (-priority, seq, job_id, data)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._total_added = 0

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict[str, Any], priority: int = PRIORITY_NORMAL) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if priority < PRIORITY_NORMAL:
            raise ValueError(f"priority must be >= {PRIORITY_NORMAL}")

        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))
        self._total_added += 1

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def peek(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = self._heap[0]
        return job_id, data

    def __len__(self) -> int:
        return len(self._heap)

    @property
    def size(self) -> int:
        return len(self._heap)

    @property
    def total_added(self) -> int:
        return self._total_added

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()

    def drain(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield jobs in processing order without stopping early."""
        while self._heap:
            yield self.get_next_job()  # type: ignore[misc]

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"