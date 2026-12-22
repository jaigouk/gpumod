import heapq
from itertools import count


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = count()

    def add_job(self, job_id: str, payload: dict | None = None, priority: int = 0) -> None:
        if payload is None:
            payload = {}
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return (job_id, payload)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def is_empty(self) -> bool:
        return not self._heap