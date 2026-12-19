from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, List, Optional, Tuple

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

Job = Tuple[str, Dict[str, Any]]


class JobQueue:
    """Priority job queue: higher priority first, FIFO within equal priority."""

    def __init__(self) -> None:
        # heap items: (-priority, insertion_order, job_id, payload)
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, payload: dict, priority: int = PRIORITY_NORMAL) -> None:
        """Enqueue a job with an optional priority (default 0 = Normal)."""
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int (0=Normal, 1=High, 2=Critical)")
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        self._size += 1

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest priority job as (job_id, payload)."""
        if self.is_empty():
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return (job_id, payload)

    def peek_next_job(self) -> Optional[Job]:
        """Return the highest priority job without removing it."""
        if self.is_empty():
            return None
        _, _, job_id, payload = self._heap[0]
        return (job_id, payload)

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by id; True if it was found."""
        for index, (_, _, candidate_id, _) in enumerate(self._heap):
            if candidate_id == job_id:
                del self._heap[index]
                heapq.heapify(self._heap)
                self._size -= 1
                return True
        return False

    def drain(self) -> List[Job]:
        """Pop every job in priority (then FIFO) order."""
        return [self.get_next_job() for _ in range(len(self))]

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __repr__(self) -> str:
        return f"{type(self).__name__}(size={self._size})"