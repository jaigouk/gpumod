import heapq
from typing import Any


class JobQueue:
    def __init__(self):
        self._queue: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0

    def add_job(self, job_id: str, job_data: dict, priority: int = 0) -> None:
        # Use negative priority so that higher priority comes first in min-heap
        # Counter ensures FIFO order for same priority
        heapq.heappush(self._queue, (-priority, self._counter, job_id, job_data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        _, _, job_id, job_data = heapq.heappop(self._queue)
        return (job_id, job_data)