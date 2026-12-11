import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._counter = 0
        self._heap = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Use negative priority so that higher priority (larger number) comes first in min-heap
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)