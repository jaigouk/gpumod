"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal (default)
    1 -> High
    2 -> Critical
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any

Payload = dict[str, Any]


@dataclass(order=True)
class _Entry:
    """Internal heap entry: highest priority first, FIFO within a priority."""

    sort_key: tuple[int, int]
    job_id: str = field(compare=False)
    payload: Payload = field(compare=False, default_factory=dict)


class JobQueue:
    """A priority queue of jobs (job_id -> payload)."""

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    PRIORITY_NAMES: dict[int, str] = {
        0: "normal",
        1: "high",
        2: "critical",
    }

    def __init__(self) -> None:
        self._heap: list[_Entry] = []
        self._counter: itertools.count[int] = itertools.count()
        self._sizes: dict[int, int] = {}

    # ------------------------------------------------------------------ add
    def add_job(self, job_id: str, payload: Payload | None = None, priority: int = 0) -> None:
        """Add a job. Higher priority runs first; ties keep insertion order."""
        priority = int(priority)
        self._heap.append(
            _Entry(
                sort_key=(-priority, next(self._counter)),
                job_id=job_id,
                payload=dict(payload) if payload is not None else {},
            )
        )
        self._sizes[priority] = self._sizes.get(priority, 0) + 1
        heapq._siftdown(self._heap, 0, len(self._heap) - 1)

    # ------------------------------------------------------------------ get
    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload)."""
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        self._sizes[entry.sort_key[0] * -1] = max(
            0, self._sizes.get(-entry.sort_key[0], 1) - 1
        )
        return entry.job_id, entry.payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        entry = self._heap[0]
        return entry.job_id, entry.payload

    # -------------------------------------------------------------- helpers
    def process_next(self, handler=None) -> tuple[str, dict] | None:
        job = self.get_next_job()
        if job is None:
            return None
        if handler is not None:
            handler(*job)
        return job

    def drain(self) -> list[tuple[str, dict]]:
        """Return all jobs in scheduling order, leaving the queue empty."""
        return [self.get_next_job() for _ in range(len(self._heap))]

    def jobs(self) -> list[tuple[str, dict, int]]:
        """All jobs in scheduling order as (job_id, payload, priority)."""
        return [
            (e.job_id, e.payload, -e.sort_key[0])
            for e in sorted(self._heap)
        ]

    def clear(self) -> None:
        self._heap.clear()
        self._sizes.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(size={len(self._heap)}, by_priority={dict(sorted(self._sizes.items(), reverse=True))})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)