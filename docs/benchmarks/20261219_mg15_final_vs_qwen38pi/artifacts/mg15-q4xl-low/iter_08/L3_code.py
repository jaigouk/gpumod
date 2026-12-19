import heapq
from collections.abc import Iterable
from itertools import count


class JobQueue:
    def __init__(self):
        self._queue: list[tuple[int, int, str, dict]] = []
        self._counter = count()

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        heapq.heappush(self._queue, (-priority, next(self._counter), job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        _, _, job_id, payload = heapq.heappop(self._queue)
        return (job_id, payload)

    def __len__(self) -> int:
        return len(self._queue)

    def __bool__(self) -> bool:
        return bool(self._queue)