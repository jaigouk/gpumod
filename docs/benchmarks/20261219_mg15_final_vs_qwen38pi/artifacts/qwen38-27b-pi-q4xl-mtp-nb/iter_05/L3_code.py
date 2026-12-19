import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        # Negate priority so that higher priority comes first in min-heap
        # Use counter to maintain FIFO order for same priority
        heapq.heappush(self._heap, (-priority, self._counter, name, payload))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        neg_priority, counter, name, payload = heapq.heappop(self._heap)
        return (name, payload)