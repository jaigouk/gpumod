from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable

NORMAL: int = 0
HIGH: int = 1
CRITICAL: int = 2

PRIORITY_NAMES: dict[int, str] = {
    0: "normal",
    1: "high",
    2: "critical",
}


class JobQueue:
    """Priority-based job queue.

    Higher priority jobs are dequeued first; jobs with equal priority keep FIFO order.
    """

    __slots__ = ("_heap", "_counter", "_count")

    def __init__(self, max_size: int | None = None) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._count = 0
        self._max_size = max_size

    # ------------------------------------------------------------------ add
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = NORMAL) -> None:
        """Enqueue a job. Higher priority runs first; ties resolved FIFO."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority < 0:
            raise ValueError("priority must be non-negative")
        if self._max_size is not None and len(self._heap) >= self._max_size:
            raise OverflowError("job queue is full")

        # heap key: (-priority, insertion_seq)  ->  max priority, then FIFO
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        self._count += 1

    # ------------------------------------------------------------------ get
    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._count -= 1
        return job_id, payload

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str) -> tuple[str, dict[str, Any]] | None:
        """Remove a specific job; returns it if found, else None."""
        for index, entry in enumerate(self._heap):
            if entry[2] == job_id:
                last = self._heap.pop()
                if index < len(self._heap):
                    heapq.heapreplace(self._heap, last)
                self._count -= 1
                return entry[2], entry[3]
        return None

    # ------------------------------------------------------------------ utils
    def drain(self) -> list[tuple[str, dict[str, Any]]]:
        """Return all jobs in execution order (highest priority first)."""
        return sorted(
            (job_id, payload) for _, _, job_id, payload in self._heap
        )

    def process(self, handler: Callable[[str, dict[str, Any]], Any]) -> list[Any]:
        """Run every job through `handler` in priority order, returning results."""
        results: list[Any] = []
        while (job := self.get_next_job()) is not None:
            results.append(handler(job[0], job[1]))
        return results

    def priority_of(self, job_id: str) -> int | None:
        for _, neg_p, jid, _ in self._heap:
            if jid == job_id:
                return -neg_p
        return None

    def clear(self) -> None:
        self._heap.clear()
        self._count = 0

    @property
    def size(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __contains__(self, job_id: object) -> bool:
        return any(entry[2] == job_id for entry in self._heap)

    def __iter__(self):
        yield from self.drain()

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={len(self._heap)})"