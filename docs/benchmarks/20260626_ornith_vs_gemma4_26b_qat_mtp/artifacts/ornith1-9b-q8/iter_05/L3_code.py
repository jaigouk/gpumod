import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        self._counter += 1
        heapq.heappush(self._heap, (-priority, self._counter, name, payload))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        neg_priority, _, name, payload = heapq.heappop(self._heap)
        return (name, payload)