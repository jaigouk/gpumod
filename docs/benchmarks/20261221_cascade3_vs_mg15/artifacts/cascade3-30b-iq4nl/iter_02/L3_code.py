import heapq
from typing import Optional, Tuple

class JobQueue:
    def __init__(self):
        self._heap: list[Tuple[int, int, str, dict]] = []
        self._seq: int = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, self._seq, name, data))
        self._seq += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        return name, data