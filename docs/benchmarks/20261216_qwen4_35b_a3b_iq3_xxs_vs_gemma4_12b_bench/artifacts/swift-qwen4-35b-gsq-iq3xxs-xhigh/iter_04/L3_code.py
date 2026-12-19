from __future__ import annotations

import heapq
import itertools
from typing import Iterator


class JobQueue:
    """Priority queue of jobs.

    - Higher priority jobs are returned first.
    - Jobs with equal priority are returned in FIFO (insertion) order.

    Priority levels: 0 = Normal, 1 = High, 2 = Critical (higher value == sooner).
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2
    MIN_PRIORITY: int = 0
    MAX_PRIORITY: int = 2

    def __init__(self, default_priority: int = NORMAL) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._default_priority = default_priority

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not self.MIN_PRIORITY <= priority <= self.MAX_PRIORITY:
            raise ValueError(
                f"priority must be in [{self.MIN_PRIORITY}, {self.MAX_PRIORITY}], got {priority}"
            )
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    # ------------------------------------------------------------- helpers

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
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

    def is_empty(self) -> bool:
        return not self._heap

    def drain(self) -> Iterator[tuple[str, dict]]:
        while self._heap:
            yield self.get_next_job()  # type: ignore[misc]

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)