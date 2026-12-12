from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, List, Optional, Tuple

Job = Tuple[str, Dict[str, Any]]


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first. Jobs sharing a priority
    are returned in FIFO order (insertion order).
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MIN_PRIORITY = 0
    MAX_PRIORITY = CRITICAL

    PRIORITY_NAMES: Dict[int, str] = {
        0: "Normal",
        1: "High",
        2: "Critical",
    }

    def __init__(self, default_priority: int = NORMAL) -> None:
        self._default_priority = default_priority
        # Heap entries: (-priority, seq, job_id, data)
        # `seq` guarantees FIFO ordering for equal priorities and
        # prevents Python from ever comparing dicts.
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()
        self._size = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        data: Optional[Dict[str, Any]] = None,
        priority: int = 0,
    ) -> str:
        """Enqueue a job. Higher priority first; equal priority -> FIFO."""
        priority = self._default_priority if priority is None else priority
        self._validate_priority(priority)
        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, job_id, data or {}))
        self._size += 1
        return job_id

    def get_next_job(self) -> Optional[Job]:
        """Remove and return (job_id, data) of the highest priority job.

        Returns None if the queue is empty.
        """
        if not self._heap:
            return None
        self._size -= 1
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[Job]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def get_next_priority(self) -> Optional[int]:
        if not self._heap:
            return None
        return -self._heap[0][0]

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return bool(self._heap)

    def jobs(self) -> List[Job]:
        """Jobs in the order they would be processed."""
        return [(job_id, data) for _, _, job_id, data in sorted(self._heap)]

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @classmethod
    def _validate_priority(cls, priority: int) -> None:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not cls.MIN_PRIORITY <= priority <= cls.MAX_PRIORITY:
            raise ValueError(
                f"priority must be in [{cls.MIN_PRIORITY}, {cls.MAX_PRIORITY}], got {priority}"
            )

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={self._size})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})  # default priority=0

    while not queue.is_empty():
        job_id, data = queue.get_next_job()
        print(job_id, data)