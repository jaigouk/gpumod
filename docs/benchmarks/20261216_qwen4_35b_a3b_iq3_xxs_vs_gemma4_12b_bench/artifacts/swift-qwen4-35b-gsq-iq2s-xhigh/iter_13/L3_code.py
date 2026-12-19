from __future__ import annotations

import heapq
import itertools
from typing import Any, Iterator


class JobQueue:
    """Priority job queue.

    Priority levels: 0 (normal) < 1 (high) < 2 (critical).
    Higher priority jobs are popped first; equal-priority jobs keep FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # entries: (-priority, seq, job_id, data)  -> min-heap behaves as max-priority
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._index: dict[str, int] = {}

    def add_job(
        self,
        job_id: str,
        data: dict[str, Any] | None = None,
        priority: int = JobQueue.NORMAL,
    ) -> str:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if priority < 0:
            raise ValueError("priority must be >= 0")

        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, job_id, dict(data or {})))
        self._index[job_id] = seq
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job (FIFO within a priority)."""
        while self._heap:
            neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
            self._index.pop(job_id, None)
            return (-neg_priority, job_id, data)
        return None

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        neg_priority, _seq, job_id, data = self._heap[0]
        return (-neg_priority, job_id, data)

    def cancel_job(self, job_id: str) -> bool:
        if job_id not in self._index:
            return False
        del self._index[job_id]
        self._heap = [e for e in self._heap if e[2] != job_id]
        heapq.heapify(self._heap)
        return True

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        snapshot = sorted(self._heap)
        for neg_priority, _seq, job_id, data in snapshot:
            yield (job_id, data)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"