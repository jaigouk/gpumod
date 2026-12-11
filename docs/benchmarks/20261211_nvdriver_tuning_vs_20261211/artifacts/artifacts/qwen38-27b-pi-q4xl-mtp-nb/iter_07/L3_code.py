import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Higher priority should be processed first.
        # heapq is a min-heap, so we negate the priority to make higher priorities come first.
        # We also use a counter for FIFO ordering among same-priority jobs.
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)