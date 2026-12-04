from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first (0=Normal, 1=High, 2=Critical).
    Jobs sharing the same priority are served in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ add
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any] | None = None,
        priority: int = 0,
    ) -> None:
        """Enqueue a job. Higher `priority` is scheduled sooner."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if payload is not None and not isinstance(payload, dict):
            raise TypeError("payload must be a dict or None")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an integer")

        with self._lock:
            # Negated priority -> min-heap behaves as max-priority queue.
            # The counter guarantees FIFO ordering for equal priorities and
            # prevents heap comparisons of job_id / payload.
            heapq.heappush(
                self._heap,
                (-priority, next(self._counter), job_id, dict(payload) if payload else {}),
            )

    # ----------------------------------------------------------------- read
    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return (job_id, payload) of the next job, else None."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = heapq.heappop(self._heap)
            return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = self._heap[0]
            return job_id, payload

    def process_next(self, handler=None) -> tuple[str, dict] | None:
        """Dequeue the next job and optionally dispatch it to `handler`."""
        job = self.get_next_job()
        if job is None:
            return None
        job_id, payload = job
        if handler is not None:
            handler(job_id, payload)
        return job

    # -------------------------------------------------------------- helpers
    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def jobs(self) -> list[tuple[int, str, dict]]:
        """Snapshot of queued jobs in scheduling order: (priority, id, payload)."""
        with self._lock:
            return sorted(
                (-neg_priority, job_id, dict(payload))
                for neg_priority, _seq, job_id, payload in self._heap
            )

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)