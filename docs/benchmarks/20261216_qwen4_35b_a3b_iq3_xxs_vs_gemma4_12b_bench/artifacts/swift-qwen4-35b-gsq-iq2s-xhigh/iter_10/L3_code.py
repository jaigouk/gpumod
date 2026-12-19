from __future__ import annotations

import heapq
import itertools
from typing import Any, Optional

PRIORITY_LEVELS: dict[str, int] = {
    "normal": 0,
    "high": 1,
    "critical": 2,
}


class JobQueue:
    """Priority job queue: higher priority first, FIFO within the same priority."""

    def __init__(self) -> None:
        # Heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        priority = self._normalize_priority(priority)
        entry = (-priority, next(self._counter), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._size += 1
        return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def __iter__(self):
        for _, _, job_id, payload in sorted(self._heap):
            yield job_id, payload

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _normalize_priority(priority: Any) -> int:
        if isinstance(priority, str):
            key = priority.strip().lower()
            if key not in PRIORITY_LEVELS:
                raise ValueError(f"Unknown priority name: {priority!r}")
            return PRIORITY_LEVELS[key]
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError(f"Priority must be an int, got {priority!r}")
        return priority