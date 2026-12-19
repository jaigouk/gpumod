from __future__ import annotations

import heapq
from typing import Any

Job = tuple[str, dict[str, Any]]


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are dequeued first; ties are broken FIFO.
    """

    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        # entries: (-priority, insertion_seq, job_id, payload)
        self._entries: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq = 0

    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not (self.MIN_PRIORITY <= priority <= self.MAX_PRIORITY):
            raise ValueError(
                f"priority must be between {self.MIN_PRIORITY} and {self.MAX_PRIORITY}, got {priority}"
            )
        heapq.heappush(self._entries, (-priority, self._seq, job_id, payload))
        self._seq += 1

    def get_next_job(self) -> Job | None:
        if not self._entries:
            return None
        _neg_priority, _seq, job_id, payload = heapq.heappop(self._entries)
        return (job_id, payload)

    def peek_next_job(self) -> Job | None:
        if not self._entries:
            return None
        _neg_priority, _seq, job_id, payload = self._entries[0]
        return (job_id, payload)

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def is_empty(self) -> bool:
        return not self._entries