import heapq
from itertools import count
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = count()

    def add_job(self, job_id: str, data: dict, priority: int = 0):
        heapq.heappush(self._queue, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        _, _, job_id, data = heapq.heappop(self._queue)
        return (job_id, data)