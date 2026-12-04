from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Iterator


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are dequeued first; jobs sharing the same
    priority are dequeued in FIFO order.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    PRIORITIES: dict[int, str] = {NORMAL: "normal", HIGH: "high", CRITICAL: "critical"}

    def __init__(self, default_priority: int = NORMAL) -> None:
        # heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._default_priority = default_priority
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any] | None = None,
        priority: int = 0,
    ) -> None:
        """Add a job with an optional priority (default 0)."""
        with self._lock:
            heapq.heappush(
                self._heap,
                (-int(priority), next(self._counter), job_id, dict(payload or {})),
            )

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest priority job as (job_id, payload)."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = heapq.heappop(self._heap)
            return job_id, payload

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the highest priority job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = self._heap[0]
            return job_id, payload

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def process_next(self, handler=None) -> tuple[str, dict[str, Any]] | None:
        job = self.get_next_job()
        if job is None:
            return None
        if handler is not None:
            handler(job[0], job[1])
        return job

    def jobs(self) -> list[tuple[int, str, dict[str, Any]]]:
        """Snapshot of pending jobs as (priority, job_id, payload), best first."""
        with self._lock:
            return [(-neg, jid, dict(pl)) for neg, _, jid, pl in sorted(self._heap)]

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        with self._lock:
            return not self._heap

    def __iter__(self) -> Iterator[tuple[str, dict[str, Any]]]:
        while not self.is_empty():
            job = self.get_next_job()
            if job is None:
                break
            yield job

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={len(self)})"