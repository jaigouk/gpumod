"""Priority-based job scheduling queue.

Priority levels
---------------
0 -> normal   (default)
1 -> high
2 -> critical

Higher priority values are scheduled first; jobs with equal priority are
scheduled in FIFO (insertion) order.
"""

from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = [
    "JobQueue",
    "PRIORITY_NORMAL",
    "PRIORITY_HIGH",
    "PRIORITY_CRITICAL",
    "PRIORITY_NAMES",
]

PRIORITY_NORMAL: int = 0
PRIORITY_HIGH: int = 1
PRIORITY_CRITICAL: int = 2

PRIORITY_NAMES: Dict[int, str] = {
    PRIORITY_NORMAL: "normal",
    PRIORITY_HIGH: "high",
    PRIORITY_CRITICAL: "critical",
}

# Internal heap entry: (-priority, sequence, job_id, payload)
_Entry = Tuple[int, int, str, dict]


def priority_name(priority: int) -> str:
    """Human readable label for a numeric priority level."""
    return PRIORITY_NAMES.get(priority, f"priority={priority}")


class JobQueue:
    """Priority queue of jobs with stable FIFO ordering inside a level."""

    __slots__ = ("_heap", "_counter", "_counts", "_lock")

    def __init__(self) -> None:
        self._heap: List[_Entry] = []
        self._counter = itertools.count()          # tie-breaker -> FIFO
        self._counts: Dict[int, int] = {}          # jobs per priority level
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # core API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, payload: dict, priority: int = PRIORITY_NORMAL) -> None:
        """Add ``job_id``/``payload`` to the queue at ``priority`` (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")

        with self._lock:
            heapq.heappush(
                self._heap,
                (-priority, next(self._counter), job_id, payload),
            )
            self._counts[priority] = self._counts.get(priority, 0) + 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, payload).

        Returns ``None`` when the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None
            priority = -self._heap[0][0]
            _, _, job_id, payload = heapq.heappop(self._heap)
            remaining = self._counts.get(priority, 1) - 1
            if remaining > 0:
                self._counts[priority] = remaining
            else:
                self._counts.pop(priority, None)
            return job_id, payload

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return the highest priority job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            return self._heap[0][2], self._heap[0][3]

    def get_next_job_with_priority(self) -> Optional[Tuple[str, dict, int]]:
        """Remove and return (job_id, payload, priority) or ``None``."""
        with self._lock:
            if not self._heap:
                return None
            priority = -self._heap[0][0]
            _, _, job_id, payload = heapq.heappop(self._heap)
            remaining = self._counts.get(priority, 1) - 1
            if remaining > 0:
                self._counts[priority] = remaining
            else:
                self._counts.pop(priority, None)
            return job_id, payload, priority

    # ------------------------------------------------------------------
    # inspection
    # ------------------------------------------------------------------
    def size(self) -> int:
        """Number of queued jobs."""
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        """True when no jobs are queued."""
        with self._lock:
            return not self._heap

    def __len__(self) -> int:
        return self.size()

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._heap)

    def counts_by_priority(self) -> Dict[int, int]:
        """Mapping of priority level -> number of queued jobs."""
        with self._lock:
            return {
                -entry[0]: count
                for (count, entry) in sorted(
                    (self._counts.get(-e[0], 0), e) for e in self._heap
                )
                if count
            }

    def jobs(self) -> List[Tuple[str, dict, int]]:
        """Snapshot of all queued jobs in scheduling order."""
        with self._lock:
            return [(-e[0], e[2], e[3]) for e in sorted(self._heap)]

    def jobs_with_priorities(self) -> List[Tuple[str, dict, int]]:
        """Alias of :meth:`jobs` for readability."""
        return self.jobs()

    def __iter__(self) -> Iterator[Tuple[str, dict, int]]:
        """Iterate over snapshots in scheduling order (non-destructive)."""
        yield from self.jobs()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        with self._lock:
            return (
                f"JobQueue(size={len(self._heap)}, "
                f"counts={self.counts_by_priority()})"
            )

    # ------------------------------------------------------------------
    # mutation helpers
    # ------------------------------------------------------------------
    def remove_job(self, job_id: str, priority: Optional[int] = None) -> bool:
        """Remove the first job matching ``job_id`` (and ``priority`` if given)."""
        with self._lock:
            for index, entry in enumerate(self._heap):
                if entry[2] != job_id:
                    continue
                if priority is not None and -entry[0] != priority:
                    continue
                heapq.heappop(self._heap)
                level = -entry[0]
                remaining = self._counts.get(level, 1) - 1
                if remaining > 0:
                    self._counts[level] = remaining
                else:
                    self._counts.pop(level, None)
                # heap invariant restored on next pop; force it now for peek()
                heapq.heapify(self._heap)
                return True
            return False

    def change_priority(self, job_id: str, new_priority: int) -> bool:
        """Re-prioritise the first job matching ``job_id``."""
        if isinstance(new_priority, bool) or not isinstance(new_priority, int):
            raise TypeError("priority must be an int")
        with self._lock:
            for index, entry in enumerate(self._heap):
                if entry[2] != job_id:
                    continue
                old_priority = -entry[0]
                self._counts[old_priority] = self._counts.get(old_priority, 1) - 1
                if self._counts[old_priority] <= 0:
                    self._counts.pop(old_priority, None)
                self._counts[new_priority] = self._counts.get(new_priority, 0) + 1
                self._heap[index] = (-new_priority, entry[1], entry[2], entry[3])
                heapq.heapify(self._heap)
                return True
            return False

    def clear(self) -> int:
        """Drop every queued job; returns how many were discarded."""
        with self._lock:
            discarded = len(self._heap)
            self._heap.clear()
            self._counts.clear()
            return discarded

    # ------------------------------------------------------------------
    # processing
    # ------------------------------------------------------------------
    def process_all(self, handler: Callable[[str, dict], Any]) -> List[Any]:
        """Drain the queue in priority order, returning handler results."""
        results: List[Any] = []
        while True:
            job = self.get_next_job()
            if job is None:
                break
            job_id, payload = job
            results.append(handler(job_id, payload))
        return results

    def process_next(self, handler: Callable[[str, dict], Any]) -> Optional[Any]:
        """Pop and run a single job; returns ``None`` if the queue was empty."""
        job = self.get_next_job()
        if job is None:
            return None
        job_id, payload = job
        return handler(job_id, payload)


if __name__ == "__main__":  # pragma: no cover - demo
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    order: List[str] = []
    while True:
        job = queue.get_next_job()
        if job is None:
            break
        order.append(job[0])
    print(order)  # ['critical', 'high', 'normal', 'normal-2']