from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first; jobs of equal priority keep FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self, max_priority: int = MAX_PRIORITY) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._max_priority = max_priority

    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if not (self.MIN_PRIORITY <= priority <= self._max_priority):
            raise ValueError(f"priority must be in {self.MIN_PRIORITY}..{self._max_priority}")
        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def drain(self) -> list[tuple[str, dict]]:
        jobs: list[tuple[str, dict]] = []
        while self._heap:
            jobs.append(self.get_next_job())  # type: ignore[arg-type]
        return jobs

    def clear(self) -> None:
        self._heap.clear()