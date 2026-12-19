from __future__ import annotations

import heapq
import itertools
from typing import Any

Job = tuple[str, dict[str, Any]]


class JobQueue:
    """Priority job queue: higher priority runs first, FIFO within equal priority."""

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq = itertools.count()
        self._cancelled: set[str] = set()
        self._size = 0

    def add_job(self, job_id: str, data: dict[str, Any] | None = None, priority: int = 0) -> str:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority < 0:
            raise ValueError("priority must be >= 0")
        heapq.heappush(self._heap, (-priority, next(self._seq), job_id, dict(data or {})))
        self._cancelled.discard(job_id)
        self._size += 1
        return job_id

    def get_next_job(self) -> Job | None:
        while self._heap:
            _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
            if job_id in self._cancelled:
                self._cancelled.discard(job_id)
                self._size -= 1
                continue
            self._size -= 1
            return job_id, dict(data)
        return None

    def peek_next_job(self) -> Job | None:
        best: tuple[int, int, str, dict[str, Any]] | None = None
        for entry in self._heap:
            if entry[2] in self._cancelled:
                continue
            if best is None or entry[:2] < best[:2]:
                best = entry
        return None if best is None else (best[2], dict(best[3]))

    def remove_job(self, job_id: str) -> bool:
        if job_id in self._cancelled:
            return False
        self._cancelled.add(job_id)
        self._size -= 1
        return True

    def clear(self) -> None:
        self._heap.clear()
        self._cancelled.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)