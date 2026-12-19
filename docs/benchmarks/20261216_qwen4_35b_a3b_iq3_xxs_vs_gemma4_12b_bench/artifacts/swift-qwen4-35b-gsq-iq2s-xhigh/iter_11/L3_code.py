import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = normal, 1 = high, 2 = critical.
    Higher priority jobs are processed first; ties are resolved FIFO.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), 0, job_id, payload))
        self._size += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return (job_id, payload)

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, _, job_id, payload = self._heap[0]
        return (job_id, payload)

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return not self._heap

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"