from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority job queue: higher priority first, FIFO within equal priority."""

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if priority < self.NORMAL:
            raise ValueError(f"priority must be >= {self.NORMAL}")

        # Negate priority so max-priority pops first; counter preserves FIFO order.
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, dict(payload)))
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # ('critical', {'type': 'critical'})
    print(queue.get_next_job())  # ('high', {'type': 'high'})
    print(queue.get_next_job())  # ('normal', {'type': 'normal'})
    print(queue.get_next_job())  # None