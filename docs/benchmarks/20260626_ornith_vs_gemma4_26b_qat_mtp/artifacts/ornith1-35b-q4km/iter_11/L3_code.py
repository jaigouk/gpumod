import heapq
from typing import Optional, Tuple

class JobQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        entry = (-priority, self._counter, name, data)
        heapq.heappush(self._heap, entry)
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        return (name, data)