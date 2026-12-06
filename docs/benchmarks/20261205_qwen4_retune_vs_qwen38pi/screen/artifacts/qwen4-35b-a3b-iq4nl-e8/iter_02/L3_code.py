from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=True)
class _Entry:
    """Internal heap entry. Smaller key = processed earlier."""
    sort_key: tuple[int, int]
    job_id: str = field(compare=False)
    payload: dict = field(compare=False)


class JobQueue:
    """
    Priority-based job queue.

    Priority levels:
        0 - Normal (default)
        1 - High
        2 - Critical

    Higher priority jobs are returned first; jobs sharing the same priority
    are returned in FIFO (insertion) order.
    """

    PRIORITIES: dict[str, int] = {
        "normal": 0,
        "high": 1,
        "critical": 2,
    }

    MAX_PRIORITY = 2
    MIN_PRIORITY = 0

    def __init__(self) -> None:
        self._heap: list[_Entry] = []
        self._counter = itertools.count()
        self._size = 0

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _coerce_priority(priority: Any) -> int:
        try:
            value = int(priority)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"priority must be an int (0, 1 or 2), got {priority!r}"
            ) from exc

        if not JobQueue.MIN_PRIORITY <= value <= JobQueue.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between {JobQueue.MIN_PRIORITY} and "
                f"{JobQueue.MAX_PRIORITY}, got {value}"
            )
        return value

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict | None = None, priority: int = 0) -> None:
        """Add a job. Higher `priority` wins; ties break FIFO."""
        level = self._coerce_priority(priority)
        seq = next(self._counter)  # monotonically increasing -> FIFO tiebreak
        entry = _Entry(
            sort_key=(-level, seq),  # negate priority so heapq pops highest first
            job_id=str(job_id),
            payload=payload if payload is not None else {},
        )
        heapq.heappush(self._heap, entry)
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Remove and return the highest priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None

        entry = heapq.heappop(self._heap)
        self._size -= 1
        return entry.job_id, entry.payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        entry = self._heap[0]
        return entry.job_id, entry.payload

    def process_all(self, handler) -> list[Any]:
        """Apply `handler(job_id, payload)` to every job, highest priority first."""
        results = []
        while self._heap:
            job_id, payload = self.get_next_job()
            results.append(handler(job_id, payload))
        return results

    def clear(self) -> None:
        self._heap.clear()
        self._counter = itertools.count()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def size(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def __bool__(self) -> bool:
        return self._size > 0

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"JobQueue(size={self._size})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)