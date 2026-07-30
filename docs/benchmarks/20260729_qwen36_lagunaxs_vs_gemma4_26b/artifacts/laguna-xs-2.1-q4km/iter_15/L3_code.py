import heapq
from typing import Optional

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        entry = (-priority, self._counter, name, data)
        heapq.heappush(self._queue, entry)
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._queue:
            return None
        entry = heapq.heappop(self._queue)
        return (entry[2], entry[3])