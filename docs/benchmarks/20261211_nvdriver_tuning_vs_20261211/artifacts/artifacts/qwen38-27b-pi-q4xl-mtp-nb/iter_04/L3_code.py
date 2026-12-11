import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (default=0)."""
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job. Returns (job_id, data) or None if queue is empty."""
        if not self._heap:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)