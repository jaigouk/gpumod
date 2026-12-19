from __future__ import annotations

import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority job queue: higher priority first, FIFO within equal priority."""

    PRIORITIES = {"normal": 0, "high": 1, "critical": 2}

    def __init__(self) -> None:
        # (-priority, sequence, job_id, payload) -> heap ordering
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self.completed: list[str] = []

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority > JobQueue.PRIORITIES["critical"]:
            raise ValueError(f"priority {priority} exceeds critical ({2})")
        heapq.heappush(
            self._heap, (-priority, next(self._counter), job_id, dict(payload))
        )

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return (job_id, dict(payload))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self.completed.append(job_id)
        return (job_id, dict(payload))

    def complete_job(self, job_id: str) -> bool:
        if job_id not in self.completed:
            return False
        self.completed.remove(job_id)
        return True

    @property
    def size(self) -> int:
        return len(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def clear(self) -> None:
        self._heap.clear()