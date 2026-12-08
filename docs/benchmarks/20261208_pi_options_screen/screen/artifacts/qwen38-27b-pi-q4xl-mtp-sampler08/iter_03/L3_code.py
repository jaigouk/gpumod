import heapq
import itertools


class JobQueue:
    def __init__(self):
        self._counter = itertools.count()
        self._heap = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        neg_priority, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)