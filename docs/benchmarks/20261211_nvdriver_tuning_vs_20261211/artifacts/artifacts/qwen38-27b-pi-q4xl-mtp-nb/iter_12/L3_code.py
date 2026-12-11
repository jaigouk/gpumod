import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (default=0)."""
        # Higher priority should be processed first.
        # We use negative priority in the heap so that higher priority comes out first.
        # The counter ensures FIFO order for jobs with the same priority.
        entry = (-priority, self._counter, job_id, data)
        heapq.heappush(self._heap, entry)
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