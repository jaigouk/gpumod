from heapq import heappush, heappop
from itertools import count


class JobQueue:
    def __init__(self):
        self._heap: list = []
        self._counter = count(0)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = heappop(self._heap)
        return (job_id, data)