import heapq
from typing import Any


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (default=0)."""
        # Use negative priority for max-heap behavior (higher priority first)
        heapq.heappush(self._heap, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job. Returns (name, data) or None if empty."""
        if not self._heap:
            return None
        neg_priority, counter, name, data = heapq.heappop(self._heap)
        return (name, data)

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0