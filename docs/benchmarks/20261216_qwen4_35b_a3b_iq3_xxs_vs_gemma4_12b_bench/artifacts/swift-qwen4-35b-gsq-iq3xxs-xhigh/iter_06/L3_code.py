from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue: higher priority first, FIFO within a priority."""

    PRIORITIES: dict[str, int] = {"normal": 0, "high": 1, "critical": 2}

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, job_id, data)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()

    @classmethod
    def _normalize_priority(cls, priority: Any) -> int:
        if isinstance(priority, str):
            try:
                return cls.PRIORITIES[priority]
            except KeyError:
                raise ValueError(f"Unknown priority level: {priority!r}") from None
        priority = int(priority)
        if priority < 0:
            raise ValueError("Priority must be non-negative")
        return priority

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> str:
        prio = self._normalize_priority(priority)
        heapq.heappush(self._heap, (-prio, next(self._counter), job_id, data))
        return job_id

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, data)."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        for index, (_, _, jid, _) in enumerate(self._heap):
            if jid == job_id:
                last = self._heap.pop()
                if index < len(self._heap):
                    self._heap[index] = last
                    heapq._siftup(self._heap, index)
                    heapq._siftdown(self._heap, index, index)
                return True
        return False

    def __len__(self) -> int:
        return len(self._heap)

    @property
    def size(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)
    print([queue.get_next_job() for _ in range(len(queue))])