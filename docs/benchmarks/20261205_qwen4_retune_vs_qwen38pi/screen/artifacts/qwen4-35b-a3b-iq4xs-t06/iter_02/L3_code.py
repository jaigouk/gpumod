from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical

    Higher priority jobs are dequeued first; jobs sharing the same
    priority are dequeued in FIFO (insertion) order.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    def __init__(self) -> None:
        # Each entry: (-priority, sequence, job_name, payload)
        # Negated priority -> max-heap on priority.
        # Monotonic sequence -> FIFO tie-break for equal priorities.
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = 0,
    ) -> None:
        """Add a job to the queue.

        Args:
            name: Identifier for the job.
            payload: Arbitrary job data (defaults to an empty dict).
            priority: 0 = Normal, 1 = High, 2 = Critical.

        Raises:
            TypeError:  if `name` is not a str or `payload` is not a dict.
            ValueError: if `priority` is not an int.
        """
        if not isinstance(name, str):
            raise TypeError(f"job name must be a str, got {type(name).__name__}")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise ValueError(f"priority must be an int, got {priority!r}")

        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), name, payload),
        )

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Remove and return the highest-priority job as (name, payload).

        Returns None if the queue is empty.
        """
        if not self._heap:
            return None

        _, _, name, payload = heapq.heappop(self._heap)
        return name, payload

    # ------------------------------------------------------------------ #
    # Convenience API
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, name, payload = self._heap[0]
        return name, payload

    def remove_job(self, name: str) -> bool:
        """Remove the highest-priority job with the given name.

        Returns True if a job was removed, False otherwise.
        """
        for index, entry in enumerate(self._heap):
            if entry[2] == name:
                heapq.heapreplace(self._heap, self._heap[-1])
                self._heap.pop()
                return True
        return False

    def jobs(self) -> List[Tuple[str, Dict[str, Any], int]]:
        """Return all jobs in dequeue order as (name, payload, priority)."""
        return [
            (name, payload, -neg_priority)
            for neg_priority, _, name, payload in sorted(self._heap)
        ]

    def clear(self) -> None:
        """Empty the queue."""
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[Tuple[str, Dict[str, Any], int]]:
        return iter(self.jobs())

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self._heap)}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    while (job := queue.get_next_job()) is not None:
        print(job)