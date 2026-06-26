from typing import Optional, Tuple, Dict, List
import heapq


class JobQueue:
    def __init__(self):
        self._heap: List[Tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, name: str, config: dict, priority: int = 0) -> None:
        self._counter += 1
        heapq.heappush(self._heap, (-priority, self._counter, name, config))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, name, config = heapq.heappop(self._heap)
        return (name, config)