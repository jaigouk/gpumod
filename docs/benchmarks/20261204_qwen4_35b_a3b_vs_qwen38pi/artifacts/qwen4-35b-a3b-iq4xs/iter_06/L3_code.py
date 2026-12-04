"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal  (default)
    1 -> High
    2 -> Critical

Higher priority jobs are dequeued first; jobs of equal priority are
dequeued in FIFO order.
"""

from __future__ import annotations

import heapq
import time
from itertools import count
from typing import Any, Callable, Iterator, Optional

NORMAL = 0
HIGH = 1
CRITICAL = 2

# Internal heap entry: (-priority, sequence, insertion_id, job_id, data)
_Entry = tuple[int, int, int, str, dict]


class JobQueue:
    """A priority queue of jobs that preserves FIFO order within a priority."""

    NORMAL: int = NORMAL
    HIGH: int = HIGH
    CRITICAL: int = CRITICAL

    def __init__(self, valid_priorities: Optional[set[int]] = None) -> None:
        self._heap: list[_Entry] = []
        self._seq = count()
        self._inserted = count()
        self._size = 0
        self._valid_priorities = valid_priorities

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        data: Optional[dict] = None,
        priority: int = 0,
    ) -> None:
        """Add a job to the queue.

        Args:
            job_id: Identifier/name of the job.
            data: Arbitrary payload associated with the job.
            priority: 0 (Normal), 1 (High), 2 (Critical). Higher wins.
        """
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if self._valid_priorities is not None and priority not in self._valid_priorities:
            raise ValueError(f"invalid priority: {priority!r}")

        payload: dict = dict(data) if data is not None else {}
        entry: _Entry = (
            -priority,
            next(self._seq),          # tie-breaker keeps same-priority jobs FIFO
            next(self._inserted),
            job_id,
            payload,
        )
        heapq.heappush(self._heap, entry)
        self._size += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, data).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, _, job_id, data = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, data

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, _, job_id, data = self._heap[0]
        return job_id, data

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Return all jobs in scheduling order as (job_id, data, priority)."""
        return [
            (job_id, data, -neg_priority)
            for neg_priority, _, _, job_id, data in sorted(self._heap)
        ]

    def remove_job(self, job_id: str) -> bool:
        """Remove the first queued job with the given id. True if found."""
        for index, entry in enumerate(self._heap):
            if entry[3] == job_id:
                heapq.heappop(self._heap)
                if self._heap:
                    last = self._heap.pop()
                    if self._heap:
                        heapq._siftup(self._heap, index)
                        heapq._siftdown(self._heap, index, last)
                self._size -= 1
                return True
        return False

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __iter__(self) -> Iterator[tuple[str, dict, int]]:
        return iter(self.jobs())

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JobQueue(size={self._size})"

    # ------------------------------------------------------------------ #
    # Optional processing loop
    # ------------------------------------------------------------------ #
    def process(self, handler: Callable[[str, dict], Any]) -> list[Any]:
        """Drain the queue, applying `handler` to each job in priority order."""
        results: list[Any] = []
        while True:
            job = self.get_next_job()
            if job is None:
                return results
            job_id, data = job
            results.append(handler(job_id, data))


def _demo() -> None:  # pragma: no cover - manual check
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)
    # -> ('critical', ...) ('high', ...) ('normal', ...) ('normal2', ...)


if __name__ == "__main__":  # pragma: no cover
    _demo()