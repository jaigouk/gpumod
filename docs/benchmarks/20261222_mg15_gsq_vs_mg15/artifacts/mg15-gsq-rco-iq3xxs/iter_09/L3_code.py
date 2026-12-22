import heapq
from typing import Dict, Tuple, Optional


class JobQueue:
    def __init__(self):
        self._heap: list = []
        self._counter: int = 0

    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, self._counter, name, payload))
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, name, payload = heapq.heappop(self._heap)
        return name, payload