import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = Normal, 1 = High, 2 = Critical.
    Higher priority is processed first; equal priority keeps FIFO order.
    """

    PRIORITIES = (0, 1, 2)

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._ids: set[str] = set()

    def add_job(self, job_id: str, payload: Optional[dict] = None, priority: int = 0) -> str:
        if job_id in self._ids:
            raise ValueError(f"Duplicate job id: {job_id}")
        if priority not in self.PRIORITIES:
            raise ValueError(f"Invalid priority {priority}; expected one of {self.PRIORITIES}")
        self._ids.add(job_id)
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload if payload is not None else {}))
        return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._ids.discard(job_id)
        return job_id, payload

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        if job_id not in self._ids:
            return False
        self._heap = [entry for entry in self._heap if entry[2] != job_id]
        heapq.heapify(self._heap)
        self._ids.discard(job_id)
        return True

    def __len__(self) -> int:
        return len(self._heap)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"