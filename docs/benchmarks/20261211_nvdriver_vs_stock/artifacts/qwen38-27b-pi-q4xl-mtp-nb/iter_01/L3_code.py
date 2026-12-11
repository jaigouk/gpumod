import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._counter = 0
        self._heap = []  # (priority_negated, counter, job_id, job_data)
        self._deque = {}  # For FIFO tracking within same priority

    def add_job(self, job_id: str, job_data: dict, priority: int = 0):
        """Add a job to the queue with optional priority."""
        # Use negative priority so that higher priority comes first in min-heap
        heapq.heappush(self._heap, (-priority, self._counter, job_id, job_data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job. Jobs with same priority are FIFO."""
        if not self._heap:
            return None
        neg_priority, counter, job_id, job_data = heapq.heappop(self._heap)
        return (job_id, job_data)

    def __len__(self):
        return len(self._heap)

    def __bool__(self):
        return bool(self._heap)