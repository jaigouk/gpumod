import heapq
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name: str, job_data: dict, priority: int = 0) -> None:
        self._counter += 1
        heapq.heappush(self._heap, (-priority, self._counter, name, job_data))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        neg_priority, _, name, job_data = heapq.heappop(self._heap)
        return (name, job_data)