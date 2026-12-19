import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority job queue: higher priority first, FIFO within equal priority."""

    PRIORITY_NORMAL = 0
    PRIORITY_HIGH = 1
    PRIORITY_CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq = itertools.count()

    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        # (-priority, seq) -> max priority first, FIFO among equal priorities
        heapq.heappush(self._heap, (-priority, next(self._seq), job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap