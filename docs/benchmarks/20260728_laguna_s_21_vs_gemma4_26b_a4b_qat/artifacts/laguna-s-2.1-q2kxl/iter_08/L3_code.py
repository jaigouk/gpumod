import heapq
from typing import Optional, Tuple, Dict

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, job_id: str, params: Dict, priority: int = 0) -> None:
        # Use negative priority for max-heap behavior with same priority FIFO ordering
        entry = (-priority, self._counter, job_id, params)
        heapq.heappush(self._queue, entry)
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict]]:
        if not self._queue:
            return None
        _, _, job_id, params = heapq.heappop(self._queue)
        return (job_id, params)