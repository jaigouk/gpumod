from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Iterator
from typing import Any

NORMAL = 0
HIGH = 1
CRITICAL = 2

VALID_PRIORITIES: tuple[int, ...] = (NORMAL, HIGH, CRITICAL)


class JobQueue:
    """Priority-based job queue with FIFO ordering within each priority level."""

    __slots__ = ("_heap", "_counter", "_processed", "_total_added")

    def __init__(self) -> None:
        # Heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._processed: list[str] = []
        self._total_added = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> str:
        """Add a job to the queue.

        Args:
            job_id: Unique identifier for the job.
            payload: Arbitrary job data.
            priority: 0 = Normal, 1 = High, 2 = Critical.

        Returns:
            The job_id that was added.
        """
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority not in VALID_PRIORITIES:
            raise ValueError(
                f"priority must be one of {VALID_PRIORITIES}, got {priority}"
            )

        heapq.heappush(
            self._heap, (-priority, next(self._counter), job_id, payload)
        )
        self._total_added += 1
        return job_id

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None

        _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
        self._processed.append(job_id)
        return job_id, payload

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, payload = self._heap[0]
        return job_id, payload

    def process_all(self, handler: Callable[[str, dict[str, Any]], Any] | None = None) -> list[Any]:
        """Drain the queue in priority order, optionally applying a handler."""
        results: list[Any] = []
        while self._heap:
            job_id, payload = self.get_next_job()  # type: ignore[misc]
            results.append(handler(job_id, payload) if handler else (job_id, payload))
        return results

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by id. Returns True if it was found."""
        for index, entry in enumerate(self._heap):
            if entry[2] == job_id:
                heapq.heappop(self._heap)
                if index < len(self._heap):
                    heapq._siftup(self._heap, index)
                return True
        return False

    def clear(self) -> None:
        self._heap.clear()

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    @property
    def processed(self) -> tuple[str, ...]:
        return tuple(self._processed)

    def priority_counts(self) -> dict[int, int]:
        counts = {level: 0 for level in VALID_PRIORITIES}
        for neg_priority, _seq, _job_id, _payload in self._heap:
            counts[-neg_priority] += 1
        return counts

    def __iter__(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Iterate over jobs in scheduling order (the queue is not drained)."""
        for neg_priority, seq, job_id, payload in sorted(self._heap):
            del neg_priority, seq
            yield job_id, payload

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self._heap)} {self.priority_counts()}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    print(queue)
    while (job := queue.get_next_job()) is not None:
        print(job)
    print("drained:", queue)