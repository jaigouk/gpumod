import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical

    Higher priority jobs are processed first; jobs with equal priority
    preserve FIFO insertion order.
    """

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._sizes: dict[str, int] = {}  # optional bookkeeping

    # ------------------------------------------------------------------
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        """Add a job with the given priority (higher numbers run first)."""
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")

        entry = (-priority, next(self._counter), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._sizes[job_id] = priority

    # ------------------------------------------------------------------
    def get_next_job(self) -> Optional[tuple[str, dict[str, Any]]]:
        """Return (job_id, payload) of the highest priority job, or None."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._sizes.pop(job_id, None)
        return job_id, payload

    # ------------------------------------------------------------------
    def peek_next_job(self) -> Optional[tuple[str, dict[str, Any]]]:
        """Peek without removing the highest priority job."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __bool__(self) -> bool:
        return bool(self._heap)


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})

    while (job := queue.get_next_job()) is not None:
        print(job)