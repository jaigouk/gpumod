"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal   (default)
    1 -> High
    2 -> Critical
Higher numbers are processed first; equal priorities keep FIFO order.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass(order=True)
class _Entry:
    neg_priority: int                       # inverted so heapq gives max priority first
    sequence: int                           # tie-breaker -> preserves FIFO
    job_id: str = field(compare=False)
    data: dict[str, Any] = field(compare=False, default_factory=dict)


class JobQueue:
    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    MAX_PRIORITY: int = 2

    def __init__(self) -> None:
        self._heap: list[_Entry] = []
        self._sequence = itertools.count()
        self._pending: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict[str, Any] | None = None,
                priority: int = 0) -> str:
        """Add `job_id`/`data` to the queue at `priority` (0 = normal)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        if priority < 0:
            raise ValueError("priority must be >= 0")

        payload = dict(data) if data is not None else {}
        entry = _Entry(-priority, next(self._sequence), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._pending[job_id] = payload
        return job_id

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Pop and return the highest-priority pending job, or None if empty."""
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        self._pending.pop(entry.job_id, None)
        return entry.job_id, entry.data

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        entry = self._heap[0]
        return entry.job_id, dict(entry.data)

    def complete_job(self, job_id: str, result: Any = None) -> Any:
        """Mark a job as finished (no-op if it is no longer pending)."""
        self._pending.pop(job_id, None)
        return result

    def remove_job(self, job_id: str) -> bool:
        """Drop a pending job; returns True if it was removed."""
        if job_id not in self._pending:
            return False
        self._pending.pop(job_id, None)
        self._heap = [e for e in self._heap if e.job_id != job_id]
        heapq.heapify(self._heap)
        return True

    def ordered_jobs(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield pending jobs in processing order without removing them."""
        for entry in sorted(self._heap):
            if entry.job_id in self._pending:
                yield entry.job_id, dict(entry.data)

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self._heap)}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)
    # ('critical', {'type': 'critical'})
    # ('high', {'type': 'high'})
    # ('normal', {'type': 'normal'})
    # ('normal-2', {'type': 'normal'})