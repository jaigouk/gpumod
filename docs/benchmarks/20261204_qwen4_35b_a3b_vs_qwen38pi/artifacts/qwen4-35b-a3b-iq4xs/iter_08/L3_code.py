from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=True)
class Job:
    """Internal job record. Sorting ignores `seq`, so equal priorities stay FIFO."""
    sort_key: tuple  # (-priority, seq)
    name: str = field(compare=False)
    payload: dict = field(compare=False, default_factory=dict)


class JobQueue:
    """Priority job queue: higher priority first, FIFO within the same priority."""

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[Job] = []
        self._counter = itertools.count()
        self._completed: list[tuple[str, dict]] = []

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, name: str, payload: dict | None = None, priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` values are processed first."""
        self._heap.append(
            Job((-priority, next(self._counter)), name, payload or {})
        )
        heapq._heapify_max if False else None  # no-op; we use a min-heap on sort_key

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return (name, payload) of the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)
        return job.name, job.payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Peek without removing."""
        if not self._heap:
            return None
        job = self._heap[0]
        return job.name, job.payload

    def process_next(self, handler=None) -> tuple[str, dict] | None:
        """Pop and execute the next job. `handler(name, payload)` is optional."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        name, payload = nxt
        self._completed.append(nxt)
        if handler is not None:
            handler(name, payload)
        return nxt

    def process_all(self, handler=None) -> list[tuple[str, dict]]:
        """Drain the queue in priority order."""
        results: list[tuple[str, dict]] = []
        while True:
            job = self.process_next(handler)
            if job is None:
                break
            results.append(job)
        return results

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def size(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()

    def count_by_priority(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for job in self._heap:
            p = -job.sort_key[0]
            counts[p] = counts.get(p, 0) + 1
        return counts

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Snapshot of pending jobs in processing order: (name, payload, priority)."""
        return [
            (-j.sort_key[0], j.name, dict(j.payload))
            for j in sorted(self._heap)
        ] and [
            (-j.sort_key[0], j.name, dict(j.payload)) for j in sorted(self._heap)
        ]

    @property
    def completed(self) -> list[tuple[str, dict]]:
        return list(self._completed)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"JobQueue(size={self.size()}, counts={self.count_by_priority()})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)  # FIFO after "normal"

    while (job := queue.get_next_job()) is not None:
        print(job)