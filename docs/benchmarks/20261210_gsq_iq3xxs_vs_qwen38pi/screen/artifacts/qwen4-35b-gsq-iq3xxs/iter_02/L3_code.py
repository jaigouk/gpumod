from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Iterator, Optional, Tuple

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

_PRIORITY_NAMES = {
    PRIORITY_NORMAL: "normal",
    PRIORITY_HIGH: "high",
    PRIORITY_CRITICAL: "critical",
}

Job = Tuple[str, dict]


class JobQueue:
    """Priority-based job queue.

    Ordering rules:
      1. Higher priority is scheduled first (2 = Critical, 1 = High, 0 = Normal).
      2. Jobs of equal priority are scheduled in FIFO (insertion) order.
    """

    __slots__ = ("_heap", "_counter", "_entries", "_max_size", "_processed")

    def __init__(self, max_size: Optional[int] = None) -> None:
        self._heap: list[tuple[int, int, str]] = []          # (-priority, seq, job_id)
        self._counter = itertools.count()                     # tie-breaker => FIFO
        self._entries: dict[str, dict[str, Any]] = {}         # job_id -> {"priority", "data"}
        self._max_size = max_size
        self._processed: list[Job] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        data: Optional[dict] = None,
        priority: int = PRIORITY_NORMAL,
    ) -> str:
        """Enqueue `job_id` with `data`, scheduled by `priority` (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        if data is not None and not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id in self._entries:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        if self._max_size is not None and len(self._entries) >= self._max_size:
            raise OverflowError(f"job queue is full (max_size={self._max_size})")

        self._entries[job_id] = {"priority": priority, "data": dict(data or {})}
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))
        return job_id

    def get_next_job(self) -> Optional[Job]:
        """Remove and return (job_id, data) of the highest priority job, else None."""
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            entry = self._entries.pop(job_id, None)      # skip lazily removed jobs
            if entry is None:
                continue
            job: Job = (job_id, entry["data"])
            self._processed.append(job)
            return job
        return None

    def peek_next_job(self) -> Optional[Job]:
        """Return the highest priority job without removing it."""
        while self._heap:
            _neg_priority, _seq, job_id = self._heap[0]
            entry = self._entries.get(job_id)
            if entry is None:                            # stale entry
                heapq.heappop(self._heap)
                continue
            return (job_id, entry["data"])
        return None

    def remove_job(self, job_id: str) -> bool:
        """Drop a queued job by id (lazy heap removal). False if not queued."""
        return self._entries.pop(job_id, None) is not None

    def clear(self) -> None:
        self._heap.clear()
        self._entries.clear()
        self._processed.clear()

    def jobs(self) -> list[Tuple[str, dict, int]]:
        """Snapshot of queued jobs in scheduling order: (job_id, data, priority)."""
        self._prune()
        return [
            (job_id, entry["data"], entry["priority"])
            for _neg_priority, _seq, job_id in sorted(self._heap)
            for entry in (self._entries.get(job_id),)
            if entry is not None
        ]

    def run_all(self, handler: Callable[[str, dict], Any]) -> list[Any]:
        """Execute every job in priority order; returns handler results."""
        results = []
        while self._heap:
            job = self.get_next_job()
            if job is None:
                break
            results.append(handler(job[0], job[1]))
        return results

    @staticmethod
    def priority_name(priority: int) -> str:
        return _PRIORITY_NAMES.get(priority, f"priority-{priority}")

    # ------------------------------------------------------------------ #
    # Introspection / dunder helpers
    # ------------------------------------------------------------------ #
    def _prune(self) -> None:
        self._heap = [
            item for item in self._heap if item[2] in self._entries
        ]
        heapq.heapify(self._heap)

    @property
    def processed(self) -> list[Job]:
        return list(self._processed)

    def priority_of(self, job_id: str) -> Optional[int]:
        entry = self._entries.get(job_id)
        return entry["priority"] if entry else None

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._entries

    def __iter__(self) -> Iterator[Job]:
        self._prune()
        for _neg_priority, _seq, job_id in sorted(self._heap):
            entry = self._entries.get(job_id)
            if entry is not None:
                yield (job_id, entry["data"])

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)}, jobs={self.jobs()!r})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)   # FIFO after "normal"

    print(queue.peek_next_job())   # ('critical', {'type': 'critical'})
    print(queue.get_next_job())    # ('critical', {'type': 'critical'})
    print(queue.get_next_job())    # ('high', {'type': 'high'})
    print(queue.get_next_job())    # ('normal', {'type': 'normal'})
    print(queue.get_next_job())    # ('normal2', {'type': 'normal'})
    print(queue.get_next_job())    # None