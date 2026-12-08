"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal    (default)
    1 -> High
    2 -> Critical

Higher priority jobs are returned/processed first; jobs sharing the same
priority are returned in FIFO insertion order.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

JobEntry = Tuple[str, Dict[str, Any]]

NORMAL = 0
HIGH = 1
CRITICAL = 2
VALID_PRIORITIES: frozenset[int] = frozenset({NORMAL, HIGH, CRITICAL})


@dataclass(frozen=True)
class Job:
    job_id: str
    payload: Dict[str, Any]
    priority: int = NORMAL
    sequence: int = 0          # insertion order, breaks priority ties (FIFO)

    @property
    def as_tuple(self) -> JobEntry:
        return (self.job_id, self.payload)


class JobQueue:
    """A queue that always surfaces the highest-priority job first."""

    __slots__ = ("_heap", "_counter", "_default_priority", "_history")

    def __init__(self, default_priority: int = NORMAL) -> None:
        if not isinstance(default_priority, int) or isinstance(default_priority, bool):
            raise TypeError("priority must be an int")
        # (-priority, sequence, job) -> min-heap behaves as max-priority-heap
        self._heap: List[Tuple[int, int, Job]] = []
        self._counter = itertools.count()
        self._default_priority = default_priority
        self._history: List[Job] = []

    # ------------------------------------------------------------------ #
    # enqueueing
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = 0,
    ) -> Job:
        """Add a job. Higher ``priority`` wins; equal priorities stay FIFO."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")

        job = Job(job_id, dict(payload or {}), priority, next(self._counter))
        heapq.heappush(self._heap, (-priority, job.sequence, job))
        return job

    def add_jobs(self, jobs: Iterable[tuple]) -> List[Job]:
        """Bulk add: (job_id, payload, priority) / (job_id, payload) / (job_id,)."""
        added: List[Job] = []
        for item in jobs:
            job_id, payload, *rest = item
            priority = rest[0] if rest else self._default_priority
            added.append(self.add_job(job_id, payload, priority))
        return added

    # ------------------------------------------------------------------ #
    # dequeueing
    # ------------------------------------------------------------------ #
    def get_next_job(self) -> Optional[JobEntry]:
        """Remove and return ``(job_id, payload)`` of the best job, or None."""
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)[2]
        self._history.append(job)
        return job.as_tuple

    def peek_next_job(self) -> Optional[JobEntry]:
        """Return the best job's tuple without removing it."""
        if not self._heap:
            return None
        return self._heap[0][2].as_tuple

    def get_next_job_object(self) -> Optional[Job]:
        """Like :meth:`get_next_job` but returns the full :class:`Job`."""
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)[2]
        self._history.append(job)
        return job

    def pop_next_job(self) -> Optional[JobEntry]:
        """Alias of :meth:`get_next_job`."""
        return self.get_next_job()

    def process_next(self, handler: Callable[[JobEntry], Any]) -> Optional[Any]:
        """Pop the next job and pass it to ``handler``; returns handler result."""
        entry = self.get_next_job()
        if entry is None:
            return None
        return handler(entry)

    def drain(self, handler: Optional[Callable[[JobEntry], Any]] = None) -> List[JobEntry]:
        """Pop every job in priority order (optionally feeding a handler)."""
        out: List[JobEntry] = []
        while self._heap:
            entry = self.get_next_job()
            if entry is None:
                break
            if handler is not None:
                handler(entry)
            out.append(entry)
        return out

    # ------------------------------------------------------------------ #
    # inspection
    # ------------------------------------------------------------------ #
    def jobs(self) -> List[Job]:
        """Pending jobs ordered by scheduling priority (best first)."""
        return [item[2] for item in sorted(self._heap)]

    def remove_job(self, job_id: str) -> bool:
        """Drop a pending job by id. Returns True if it was found."""
        for index, item in enumerate(self._heap):
            if item[2].job_id == job_id:
                self._heap.pop(index)
                heapq.heapify(self._heap)
                return True
        return False

    @property
    def history(self) -> List[Job]:
        """Jobs already handed out, in dispatch order."""
        return list(self._history)

    def clear(self) -> None:
        self._heap.clear()
        self._history.clear()

    def size(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[JobEntry]:
        return iter(self.jobs() and [job.as_tuple for job in self.jobs()] or [])

    def __contains__(self, job_id: object) -> bool:
        return any(item[2].job_id == job_id for item in self._heap)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"JobQueue(pending={len(self._heap)}, dispatched={len(self._history)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})

    assert queue.peek_next_job() == ("critical", {"type": "critical"})
    assert queue.get_next_job() == ("critical", {"type": "critical"})
    assert queue.get_next_job() == ("high", {"type": "high"})
    assert queue.get_next_job() == ("normal", {"type": "normal"})     # FIFO among 0
    assert queue.get_next_job() == ("normal-2", {"type": "normal"})   # FIFO among 0
    assert queue.get_next_job() is None
    assert queue.is_empty()
    print("priority queue OK")