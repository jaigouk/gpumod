from __future__ import annotations

import heapq
import itertools
from typing import Dict, Optional, Tuple


class JobQueue:
    """Priority job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first; jobs sharing the same
    priority are processed in FIFO order.
    """

    PRIORITIES = {0: "Normal", 1: "High", 2: "Critical"}

    def __init__(self) -> None:
        # (-priority, sequence, job_id, payload)
        self._heap: list[Tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._ids: set[str] = set()
        self._size = 0

    def add_job(
        self,
        job_id: str,
        data: dict,
        priority: int = 0,
    ) -> None:
        """Add a job with the given priority (0=Normal, 1=High, 2=Critical)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an integer")
        if priority not in self.PRIORITIES:
            raise ValueError(
                f"priority must be one of {sorted(self.PRIORITIES)}"
            )
        if job_id in self._ids:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        self._ids.add(job_id)
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))
        self._size += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Peek at the highest priority job without removing it.

        Returns (job_id, data) or None when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        self._ids.discard(job_id)
        self._size -= 1
        return job_id, data

    def remove_job(self, job_id: str) -> Optional[Tuple[str, dict]]:
        """Remove a specific job by id. Returns (job_id, data) or None."""
        if job_id not in self._ids:
            return None
        heap = [entry for entry in self._heap if entry[2] != job_id]
        self._heap = heap
        heapq.heapify(self._heap)
        self._ids.discard(job_id)
        self._size = len(heap)
        return job_id, None

    def clear(self) -> None:
        self._heap.clear()
        self._ids.clear()
        self._size = 0

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def peek_all(self) -> list[Tuple[int, str, dict]]:
        """Snapshot of the queue in processing order: [(priority, job_id, data)]."""
        return [(-neg, job_id, data) for neg, _, job_id, data in sorted(self._heap)]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self._size})"