import heapq
import itertools

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = itertools.count()

    def add_job(self, job: str, data: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), job, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job, data = heapq.heappop(self._heap)
        return job, data