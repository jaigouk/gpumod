import heapq
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first (2: Critical, 1: High, 0: Normal).
    Jobs with equal priority are processed in FIFO order.
    """

    def __init__(self):
        # Each entry: (priority_desc, sequence, job_id, data)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0
        self._ids: set[str] = set()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with the given priority (default 0)."""
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if job_id in self._ids:
            raise ValueError(f"duplicate job_id: {job_id}")
        heapq.heappush(
            self._heap,
            (-priority, self._counter, job_id, data),
        )
        self._counter += 1
        self._ids.add(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, data)."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
        self._ids.discard(job_id)
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = self._heap[0]
        return job_id, data

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._ids.clear()
        self._counter = 0