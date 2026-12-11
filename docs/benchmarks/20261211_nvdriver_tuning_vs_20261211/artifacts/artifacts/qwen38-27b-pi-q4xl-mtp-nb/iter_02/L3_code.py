import heapq
from typing import Any


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (higher number = higher priority)."""
        # Negate priority so that heapq (min-heap) processes highest priority first.
        # Use counter as tie-breaker to maintain FIFO order for same priority.
        self._heap.append((-priority, self._counter, job_id, data))
        heapq.heapify(self._heap)
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get and remove the highest priority job. Returns (job_id, data) or None if empty."""
        if not self._heap:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0