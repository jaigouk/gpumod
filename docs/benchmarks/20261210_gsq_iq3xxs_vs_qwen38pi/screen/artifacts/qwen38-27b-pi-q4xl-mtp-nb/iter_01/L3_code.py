import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, metadata: dict, priority: int = 0) -> None:
        # Higher priority should be processed first, so we negate priority for min-heap
        # Counter ensures FIFO order for same priority (lower counter = earlier added)
        heapq.heappush(self._heap, (-priority, self._counter, job_id, metadata))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        neg_priority, counter, job_id, metadata = heapq.heappop(self._heap)
        return (job_id, metadata)