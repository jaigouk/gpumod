from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority job queue.

    Higher priority jobs are returned first; jobs sharing a priority keep FIFO order.
    Priority levels: 0 = Normal (default), 1 = High, 2 = Critical.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    __slots__ = ("_heap", "_counter")

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = 0) -> None:
        """Queue a job. Higher priority => processed sooner; ties keep FIFO order."""
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest priority job as (job_id, data), or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        """Drop a pending job by id. Returns True if it was found."""
        for index, entry in enumerate(self._heap):
            if entry[2] == job_id:
                self._heap[index] = self._heap[-1]
                self._heap.pop()
                heapq.heapify(self._heap)
                return True
        return False

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})

    while (job := queue.get_next_job()) is not None:
        print(job)