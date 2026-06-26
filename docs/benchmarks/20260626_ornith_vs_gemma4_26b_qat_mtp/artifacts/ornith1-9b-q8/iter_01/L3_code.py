import heapq
from collections import deque

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0
        self._heap_size = 0

    def add_job(self, name: str, params: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, self._counter, name, params))
        self._counter += 1
        self._heap_size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, params = heapq.heappop(self._heap)
        self._heap_size -= 1
        return (name, params)

    @property
    def size(self) -> int:
        return self._heap_size