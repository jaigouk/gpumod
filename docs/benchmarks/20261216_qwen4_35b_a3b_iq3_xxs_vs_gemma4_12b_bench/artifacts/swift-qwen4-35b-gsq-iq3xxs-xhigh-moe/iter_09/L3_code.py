from __future__ import annotations

import heapq
from itertools import count
from typing import Any

# Priority levels
NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """Priority job queue: higher priority first, FIFO within the same priority."""

    def __init__(self) -> None:
        # (negated priority, sequence, job_id, metadata)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = count()

    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        metadata: dict[str, Any] | None = None,
        priority: int = NORMAL,
    ) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, metadata or {}))

    # ------------------------------------------------------------------ #
    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, metadata = heapq.heappop(self._heap)
        return job_id, metadata

    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, metadata = self._heap[0]
        return job_id, metadata

    # ------------------------------------------------------------------ #
    def remove_job(self, job_id: str) -> bool:
        for index, item in enumerate(self._heap):
            if item[2] == job_id:
                heapq.heappop(self._heap)  # drop head, then lazily filter
                self._heap = [item for item in self._heap if item[2] != job_id]
                heapq.heapify(self._heap)
                return True
        return False

    # ------------------------------------------------------------------ #
    def is_empty(self) -> bool:
        return not self._heap

    def __len__(self) -> int:
        return len(self._heap)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(pending={len(self._heap)})"