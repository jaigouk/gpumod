import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Higher priority should be processed first.
        # Since heapq is a min-heap, we negate the priority so that higher priorities come out first.
        # For same priority, FIFO order is maintained by using a counter as tie-breaker.
        self._heap.append((-priority, self._counter, job_id, data))
        heapq.heapify(self._heap)
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)