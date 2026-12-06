from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Iterator


PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

PRIORITY_NAMES: dict[int, str] = {
    PRIORITY_NORMAL: "normal",
    PRIORITY_HIGH: "high",
    PRIORITY_CRITICAL: "critical",
}

MIN_PRIORITY = min(PRIORITY_NAMES)
MAX_PRIORITY = max(PRIORITY_NAMES)


@dataclass(order=True)
class _JobEntry:
    # Negative priority => heapq (min-heap) behaves as a max-priority queue.
    neg_priority: int
    sequence: int
    name: str = field(compare=False)
    data: dict = field(compare=False)

    @property
    def priority(self) -> int:
        return -self.neg_priority


class JobQueue:
    """Priority job queue with FIFO ordering inside each priority level."""

    def __init__(self, jobs: list[tuple[str, dict, int]] | None = None) -> None:
        self._heap: list[_JobEntry] = []
        self._index: dict[int, _JobEntry] = {}
        self._counter = itertools.count()
        self._sizes: dict[int, int] = {p: 0 for p in PRIORITY_NAMES}
        if jobs:
            for name, data, priority in jobs:
                self.add_job(name, data, priority=priority)

    # ------------------------------------------------------------------ API

    def add_job(self, name: str, data: dict | None = None, priority: int = 0) -> int:
        """Enqueue a job. Higher `priority` values are processed first."""
        priority = self._validate_priority(priority)
        sequence = next(self._counter)
        entry = _JobEntry(-priority, sequence, str(name), data if data is not None else {})
        heapq.heappush(self._heap, entry)
        self._index[sequence] = entry
        self._sizes[priority] += 1
        return sequence

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority (oldest) job, or None."""
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        self._index.pop(entry.sequence, None)
        self._sizes[entry.priority] -= 1
        return entry.name, entry.data

    def peek(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        entry = self._heap[0]
        return entry.name, entry.data

    def remove_job(self, job_id: int) -> tuple[str, dict] | None:
        """Remove a specific job by the id returned from `add_job`."""
        entry = self._index.pop(job_id, None)
        if entry is None:
            return None
        self._heap.remove(entry)
        heapq.heapify(self._heap)
        self._sizes[entry.priority] -= 1
        return entry.name, entry.data

    def clear(self) -> None:
        self._heap.clear()
        self._index.clear()
        self._counter = itertools.count()
        self._sizes = {p: 0 for p in PRIORITY_NAMES}

    def priority_counts(self) -> dict[int, int]:
        return dict(self._sizes)

    def jobs(self) -> list[tuple[str, dict, int]]:
        """All jobs in scheduling order as (name, data, priority)."""
        return [(e.name, e.data, e.priority) for e in sorted(self._heap)]

    def is_empty(self) -> bool:
        return not self._heap

    def size(self) -> int:
        return len(self._heap)

    # ----------------------------------------------------------- Dunders

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        yield from self.jobs() and ((n, d) for n, d, _ in self.jobs())

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)}, counts={self.priority_counts()})"

    # ------------------------------------------------------------ Internals

    @staticmethod
    def _validate_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not MIN_PRIORITY <= priority <= MAX_PRIORITY:
            raise ValueError(
                f"priority must be between {MIN_PRIORITY} and {MAX_PRIORITY} "
                f"({PRIORITY_NAMES}), got {priority}"
            )
        return priority


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})

    while (job := queue.get_next_job()) is not None:
        print(job)