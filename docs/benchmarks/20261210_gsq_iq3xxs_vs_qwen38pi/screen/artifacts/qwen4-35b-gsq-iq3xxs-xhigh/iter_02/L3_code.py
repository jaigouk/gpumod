from __future__ import annotations

import heapq
import itertools
import threading
from collections.abc import Iterator
from typing import Any

Job = tuple[str, dict[str, Any]]

PRIORITY_NORMAL: int = 0
PRIORITY_HIGH: int = 1
PRIORITY_CRITICAL: int = 2


class JobQueue:
    """Priority-based job queue.

    Higher priority jobs are returned first; jobs sharing the same priority
    are returned in FIFO order.

    Priorities: 0 = Normal (default), 1 = High, 2 = Critical.
    """

    __slots__ = ("_heap", "_seq", "_priorities", "_cancelled", "_lock")

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq: "itertools.count[int]" = itertools.count()
        self._priorities: dict[str, int] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ add
    def add_job(
        self,
        job_id: str,
        data: dict[str, Any],
        priority: int = PRIORITY_NORMAL,
    ) -> str:
        """Enqueue a job. Returns the job_id."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority < 0:
            raise ValueError("priority must be non-negative")

        with self._lock:
            self._priorities.pop(job_id, None)
            self._cancelled.discard(job_id)
            heapq.heappush(self._heap, (-priority, next(self._seq), job_id, data))
            self._priorities[job_id] = priority
        return job_id

    # ------------------------------------------------------------------ read
    def _next_valid(self) -> Job | None:
        """First live entry in the heap (assumes lock held)."""
        for entry in sorted(self._heap):
            job_id = entry[2]
            if job_id not in self._cancelled:
                return job_id, entry[3]
        return None

    def get_next_job(self) -> Job | None:
        """Remove and return the highest priority job as (job_id, data)."""
        with self._lock:
            while self._heap:
                _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
                if job_id in self._cancelled:
                    self._cancelled.discard(job_id)
                    self._priorities.pop(job_id, None)
                    continue
                self._priorities.pop(job_id, None)
                return job_id, data
            return None

    def peek_next_job(self) -> Job | None:
        """Return the highest priority job without removing it."""
        with self._lock:
            self._prune()
            return self._next_valid()

    def get_jobs_by_priority(self, priority: int) -> list[Job]:
        """All queued jobs at a given priority, in FIFO order."""
        with self._lock:
            return [
                (e[2], e[3])
                for e in sorted(self._heap)
                if e[0] == -priority and e[2] not in self._cancelled
            ]

    # ---------------------------------------------------------------- mutate
    def update_priority(self, job_id: str, priority: int) -> bool:
        """Change the priority of a queued job."""
        if isinstance(priority, bool) or not isinstance(priority, int) or priority < 0:
            raise ValueError("priority must be a non-negative int")
        with self._lock:
            if job_id in self._cancelled or job_id not in self._priorities:
                return False
            data = next(e[3] for e in self._heap if e[2] == job_id)
            self._cancelled.add(job_id)  # retire the stale heap entry
            heapq.heappush(self._heap, (-priority, next(self._seq), job_id, data))
            self._priorities[job_id] = priority
            return True

    def remove_job(self, job_id: str) -> bool:
        """Remove a job from the queue. Returns True if it was present."""
        with self._lock:
            if job_id in self._cancelled:
                return False
            if job_id not in self._priorities:
                return False
            self._cancelled.add(job_id)
            self._priorities.pop(job_id, None)
            return True

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._priorities.clear()
            self._cancelled.clear()

    def _prune(self) -> None:
        with self._lock:
            cancelled = self._cancelled
            self._heap = [e for e in self._heap if e[2] not in cancelled]
            for job_id in list(self._priorities):
                if job_id in cancelled:
                    del self._priorities[job_id]
            heapq.heapify(self._heap)

    # ----------------------------------------------------------------- state
    def __len__(self) -> int:
        with self._lock:
            self._prune()
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    @property
    def priorities(self) -> dict[str, int]:
        with self._lock:
            self._prune()
            return dict(self._priorities)

    def __iter__(self) -> Iterator[Job]:
        with self._lock:
            self._prune()
            jobs = self._heap
        for _neg_priority, _seq, job_id, data in sorted(jobs):
            yield job_id, data

    def __repr__(self) -> str:
        return f"{type(self).__name__}(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})

    while (job := queue.get_next_job()) is not None:
        print(job)