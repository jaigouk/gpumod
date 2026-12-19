from __future__ import annotations

import heapq
import itertools
from typing import Any

NORMAL = 0
HIGH = 1
CRITICAL = 2
PRIORITY_LEVELS = (NORMAL, HIGH, CRITICAL)


class JobQueue:
    """Priority job queue: higher priority first, FIFO within a priority."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = NORMAL) -> None:
        entry = (-priority, next(self._counter), len(self._heap), job_id, data)
        heapq.heappush(self._heap, entry)
        self._size += 1

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, _, job_id, data = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, _, job_id, data = self._heap[0]
        return job_id, data

    def __len__(self) -> int:
        return self._size

    @property
    def size(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0