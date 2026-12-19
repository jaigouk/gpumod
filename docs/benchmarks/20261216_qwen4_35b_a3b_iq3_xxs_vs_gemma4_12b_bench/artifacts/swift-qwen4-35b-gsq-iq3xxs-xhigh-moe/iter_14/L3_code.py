import heapq
from itertools import count
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Higher priority values are served first (0 normal, 1 high, 2 critical);
    jobs with equal priority are served FIFO.
    """

    def __init__(self, max_priority: int = 2) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = count()
        self._max_priority = max_priority

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = 0) -> None:
        if priority > self._max_priority:
            raise ValueError(
                f"priority must be <= {self._max_priority}, got {priority}"
            )
        # Negated priority (max-first) + arrival counter (FIFO tie-break).
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority job as (job_id, data)."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Highest-priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. Returns True if it was found and removed."""
        for i, (_, _, jid, _) in enumerate(self._heap):
            if jid == job_id:
                heapq.heappop(self._heap)
                if self._heap:
                    heapq.heapify(self._heap)  # remove arbitrary element safely
                return True
        return False

    def count_priority(self, priority: int) -> int:
        return sum(1 for p, _, _, _ in self._heap if -p == priority)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)