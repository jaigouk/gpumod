import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Use negative priority for max-heap behavior (higher priority first)
        # Counter ensures FIFO order for same priority
        heapq.heappush(self._queue, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._queue:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._queue)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0