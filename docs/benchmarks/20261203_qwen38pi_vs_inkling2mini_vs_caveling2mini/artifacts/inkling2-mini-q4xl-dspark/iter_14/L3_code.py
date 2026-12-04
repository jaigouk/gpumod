import heapq
from itertools import count

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = count()

    def add_job(self, name: str, metadata: dict, priority: int = 0):
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), name, metadata)
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, metadata = heapq.heappop(self._heap)
        return name, metadata