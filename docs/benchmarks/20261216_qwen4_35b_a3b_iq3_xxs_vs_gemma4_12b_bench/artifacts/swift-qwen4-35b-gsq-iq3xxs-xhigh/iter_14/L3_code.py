from __future__ import annotations

import heapq
import itertools
from typing import Any

NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """Priority job queue: higher priority first, FIFO within a priority."""

    def __init__(self) -> None:
        # entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = NORMAL) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        return self._heap[0][2], self._heap[0][3]

    def remove(self, job_id: str) -> bool:
        for i, entry in enumerate(self._heap):
            if entry[2] == job_id:
                heapq.heappop(self._heap)
                if self._heap:
                    self._heap[i] = self._heap[-1]
                    self._heap.pop()
                    heapq._heapify_max(self._heap) if False else None
                    # rebuild heap after hole-fill
                    for j in range(len(self._heap) // 2, -1, -1):
                        heapq._siftup(self._heap, j)
                return True
        return False

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()


if __name__ == "__main__":
    q = JobQueue()
    q.add_job("normal", {"type": "normal"}, priority=0)
    q.add_job("critical", {"type": "critical"}, priority=2)
    q.add_job("high", {"type": "high"}, priority=1)
    q.add_job("normal2", {"type": "normal"}, priority=0)

    order = []
    while (job := q.get_next_job()) is not None:
        order.append(job[0])
    print(order)  # ['critical', 'high', 'normal', 'normal2']