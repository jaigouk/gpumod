import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        # Negate priority so that higher priority values are processed first
        # Use counter as tie-breaker to maintain FIFO order for same priority
        heapq.heappush(self._heap, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        neg_priority, counter, name, data = heapq.heappop(self._heap)
        return (name, data)