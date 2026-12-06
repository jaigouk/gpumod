"""Priority-based job scheduling for a job queue.

Priority levels:
    0 -> Normal (default)
    1 -> High
    2 -> Critical

Higher priority jobs are popped first; jobs sharing a priority keep FIFO order.
"""

from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Callable, Iterator

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

PRIORITY_NAMES: dict[int, str] = {
    PRIORITY_NORMAL: "normal",
    PRIORITY_HIGH: "high",
    PRIORITY_CRITICAL: "critical",
}

MAX_PRIORITY = PRIORITY_CRITICAL


class JobQueue:
    """Binary-heap backed queue: (-priority, seq) ordering gives priority + FIFO."""

    __slots__ = ("_heap", "_counter", "_lock", "_max_priority")

    def __init__(self, max_priority: int = MAX_PRIORITY) -> None:
        # heap entries: (-priority, sequence, job_id, metadata)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._lock = threading.RLock()
        self._max_priority = int(max_priority)

    # ------------------------------------------------------------------ api
    def add_job(
        self,
        job_id: str,
        metadata: dict[str, Any] | None = None,
        priority: int = PRIORITY_NORMAL,
    ) -> str:
        """Enqueue `job_id` with `metadata` at `priority` (default 0)."""
        priority = self._clamp_priority(priority)
        meta = dict(metadata) if metadata else {}
        meta["priority"] = priority
        meta["priority_name"] = PRIORITY_NAMES.get(priority, f"level-{priority}")

        with self._lock:
            heapq.heappush(
                self._heap,
                (-priority, next(self._counter), job_id, meta),
            )
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return (job_id, metadata) of the highest priority job."""
        with self._lock:
            if not self._heap:
                return None
            neg_priority, _seq, job_id, meta = heapq.heappop(self._heap)
            meta["priority"] = -neg_priority
            return job_id, meta

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return (job_id, metadata) of the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            neg_priority, _seq, job_id, meta = self._heap[0]
            return job_id, dict(meta, priority=-neg_priority)

    def remove_job(self, job_id: str) -> bool:
        """Cancel a queued job. Returns True if it was found and removed."""
        with self._lock:
            for index, (_p, _s, candidate, _m) in enumerate(self._heap):
                if candidate == job_id:
                    self._heap[index] = self._heap[-1]
                    self._heap.pop()
                    heapq.heapify(self._heap)
                    return True
            return False

    def process(self, handler: Callable[[str, dict], Any]) -> list[Any]:
        """Drain the queue in priority order, applying `handler` to each job."""
        results: list[Any] = []
        while True:
            job = self.get_next_job()
            if job is None:
                return results
            job_id, meta = job
            results.append(handler(job_id, meta))

    def snapshot(self) -> list[tuple[str, int, dict]]:
        """Return queued jobs as (job_id, priority, metadata), in pop order."""
        with self._lock:
            return [
                (job_id, -neg_priority, dict(meta))
                for neg_priority, _seq, job_id, meta in sorted(self._heap)
            ]

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def reprioritize(self, job_id: str, priority: int) -> bool:
        """Change the priority of a queued job."""
        priority = self._clamp_priority(priority)
        with self._lock:
            for index, (_p, seq, candidate, meta) in enumerate(self._heap):
                if candidate == job_id:
                    self._heap[index] = (-priority, seq, job_id, dict(meta, priority=priority))
                    heapq.heapify(self._heap)
                    return True
            return False

    # ------------------------------------------------------------- helpers
    def _clamp_priority(self, priority: int) -> int:
        try:
            priority = int(priority)
        except (TypeError, ValueError):
            priority = PRIORITY_NORMAL
        return min(priority, self._max_priority)

    # ----------------------------------------------------------- dunders
    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        return bool(len(self))

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        while True:
            job = self.peek_next_job()
            if job is None:
                return
            yield job

    def __repr__(self) -> str:  # pragma: no cover
        return f"<JobQueue pending={len(self)}>"


def build_demo_queue() -> JobQueue:
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    return queue


if __name__ == "__main__":
    q = build_demo_queue()
    while (job := q.get_next_job()) is not None:
        print(job)