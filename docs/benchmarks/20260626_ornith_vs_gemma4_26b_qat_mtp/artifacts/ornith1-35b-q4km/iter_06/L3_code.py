import heapq
import itertools

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = itertools.count()

    def add_job(self, name: str, metadata: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), name, metadata))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, metadata = heapq.heappop(self._heap)
        return name, metadata