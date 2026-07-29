import heapq
from typing import Dict, Tuple, Optional

class JobQueue:
    def __init__(self):
        self._queue: list = []
        self._counter: int = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        heapq.heappush(self._queue, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._queue:
            return None
        _, _, job_id, data = heapq.heappop(self._queue)
        return job_id, data