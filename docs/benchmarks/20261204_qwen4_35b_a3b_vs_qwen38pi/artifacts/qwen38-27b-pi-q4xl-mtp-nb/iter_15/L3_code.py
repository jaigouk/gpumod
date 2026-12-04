import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (default=0)."""
        heapq.heappush(self._heap, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Get the highest priority job. Returns None if queue is empty."""
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        return (name, data)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return len(self._heap) > 0