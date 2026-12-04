import heapq
from itertools import count


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = count()

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload