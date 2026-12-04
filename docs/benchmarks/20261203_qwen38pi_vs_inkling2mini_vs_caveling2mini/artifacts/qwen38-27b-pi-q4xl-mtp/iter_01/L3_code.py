import heapq
from typing import Any


class JobQueue:
    def __init__(self):
        self._queue: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0

    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        # Use negative priority for min-heap to get highest priority first
        # Counter ensures FIFO order for same priority
        heapq.heappush(self._queue, (-priority, self._counter, name, payload))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        neg_priority, counter, name, payload = heapq.heappop(self._queue)
        return (name, payload)