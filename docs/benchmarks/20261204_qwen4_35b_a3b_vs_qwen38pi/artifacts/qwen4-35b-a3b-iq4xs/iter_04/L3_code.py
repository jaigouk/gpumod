from __future__ import annotations

import heapq
import threading
from typing import Any, Callable, Iterator

__all__ = ["JobQueue"]


class JobQueue:
    """Priority-based job scheduling queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Jobs are always popped highest-priority-first; jobs sharing the same
    priority are served in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MIN_PRIORITY = NORMAL
    MAX_PRIORITY = CRITICAL

    def __init__(self, default_priority: int = NORMAL) -> None:
        # Heap entries: (-priority, sequence, job_id, data)
        # `-priority` gives max-priority-first ordering from a min-heap,
        # `sequence` breaks ties so equal priorities stay FIFO.
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0
        self._default_priority: int = int(default_priority)
        self._lock: threading.RLock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict, priority: int | None = None) -> None:
        """Enqueue a job with an optional priority (default = 0 / Normal)."""
        if priority is None:
            priority = self._default_priority
        priority = int(priority)
        with self._lock:
            heapq.heappush(
                self._heap, (-priority, self._counter, str(job_id), data)
            )
            self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the (job_id, data) of the highest priority job.

        Returns None when the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None
            _neg_priority, _sequence, job_id, data = heapq.heappop(self._heap)
            return job_id, data

    def peek(self) -> tuple[str, dict, int] | None:
        """Return (job_id, data, priority) of the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            neg_priority, _sequence, job_id, data = self._heap[0]
            return job_id, data, -neg_priority

    # ------------------------------------------------------------------ #
    # Processing helpers
    # ------------------------------------------------------------------ #
    def process_next(self, handler: Callable[[str, dict], Any]) -> Any | None:
        """Pop the next job, pass it to `handler`, and return the handler result."""
        job = self.get_next_job()
        if job is None:
            return None
        return handler(job[0], job[1])

    def process_all(self, handler: Callable[[str, dict], Any]) -> int:
        """Process every job in priority order. Returns number of jobs handled."""
        count = 0
        while self._heap:
            job = self.get_next_job()
            if job is None:
                break
            handler(job[0], job[1])
            count += 1
        return count

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._heap)

    def __iter__(self) -> Iterator[tuple[str, dict, int]]:
        """Iterate over (job_id, data, priority) in scheduled execution order."""
        with self._lock:
            snapshot = sorted(self._heap, key=lambda item: (item[0], item[1]))
        for neg_priority, _sequence, job_id, data in snapshot:
            yield job_id, data, -neg_priority

    def is_empty(self) -> bool:
        return len(self) == 0

    def count_by_priority(self) -> dict[int, int]:
        with self._lock:
            counts: dict[int, int] = {}
            for neg_priority, _seq, _job_id, _data in self._heap:
                p = -neg_priority
                counts[p] = counts.get(p, 0) + 1
            return counts

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._counter = 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        with self._lock:
            return f"<JobQueue size={len(self._heap)} {self.count_by_priority()}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})
    queue.add_job("critical-2", {"type": "critical"}, priority=JobQueue.CRITICAL)

    while (job := queue.get_next_job()) is not None:
        print(job)