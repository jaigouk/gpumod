import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job scheduler.

    Priority levels:
        2 - Critical
        1 - High
        0 - Normal (default)

    Higher priority jobs are returned first. Jobs with equal priority are
    returned in the order they were added (FIFO).
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # Each entry: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._job_ids: set[str] = set()

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Add a job to the queue with the given priority."""
        if job_id in self._job_ids:
            raise ValueError(f"Duplicate job id: {job_id!r}")
        entry = (-int(priority), next(self._counter), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._job_ids.add(job_id)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, payload)."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._job_ids.discard(job_id)
        return job_id, payload

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        """Remove a job by id. Returns True if it was found and removed."""
        for i, entry in enumerate(self._heap):
            if entry[2] == job_id:
                self._heap[i] = self._heap[-1]
                self._heap.pop()
                heapq._heapify_max(self._heap) if False else None
                heapq.heapify(self._heap)
                self._job_ids.discard(job_id)
                return True
        return False

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self):
        """Iterate over jobs in scheduling order without consuming them."""
        for entry in sorted(self._heap, key=lambda e: (e[0], e[1])):
            yield entry[2], entry[3]