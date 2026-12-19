"""Priority-based job scheduling queue.

Priority levels: 0 = normal (default), 1 = high, 2 = critical.
Higher priority first; ties resolved FIFO.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Iterator

NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """Priority queue of jobs: (-priority, insertion_seq, job_id, payload)."""

    PRIORITY_NAMES = {NORMAL: "normal", HIGH: "high", CRITICAL: "critical"}

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter: Iterator[int] = itertools.count()
        self.completed: list[tuple[str, dict[str, Any]]] = []

    # ------------------------------------------------------------------ core
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any] | None = None,
        priority: int = NORMAL,
    ) -> None:
        """Enqueue `job_id`; higher `priority` is processed earlier."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")

        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_id, dict(payload or {})),
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
        self.completed.append((job_id, payload))
        return job_id, payload

    # ------------------------------------------------------------------ extras
    def peek_next_job(self) -> tuple[str, dict] | None:
        """Highest priority job without removing it."""
        return None if not self._heap else (self._heap[0][2], self._heap[0][3])

    def remove_job(self, job_id: str) -> bool:
        """Drop a pending job by id; True if found."""
        for i, entry in enumerate(self._heap):
            if entry[2] == job_id:
                heapq.heappop(self._heap)
                del self._heap[i]
                heapq.heapify(self._heap)
                return True
        return False

    def drain(self, handler) -> None:
        """Pop every job and pass (job_id, payload) to `handler`."""
        while self._heap:
            job_id, payload = self.get_next_job()
            assert job_id is not None and payload is not None
            handler(job_id, payload)

    def priority_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for neg_priority, _, _, _ in self._heap:
            counts[-neg_priority] = counts.get(-neg_priority, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def clear(self) -> None:
        self._heap.clear()


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while queue:
        print(queue.get_next_job())
    # critical, high, normal, normal2