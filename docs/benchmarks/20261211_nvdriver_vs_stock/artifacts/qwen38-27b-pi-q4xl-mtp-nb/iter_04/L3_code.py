import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Use negative priority so that higher priority (larger number) comes first in min-heap
        # Counter ensures FIFO order for same priority
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)