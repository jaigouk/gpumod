from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Optional, Tuple


class JobQueue:
    """Priority job queue.

    Priority levels: 0 = Normal, 1 = High, 2 = Critical (higher value = processed first).
    Jobs of equal priority are served in FIFO order.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    # ------------------------------------------------------------------ add

    def add_job(
        self,
        job_id: str,
        data: Optional[dict] = None,
        priority: int = 0,
    ) -> None:
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if data is not None and not isinstance(data, dict):
            raise TypeError(f"data must be a dict or None, got {type(data).__name__}")

        # Negate priority so higher priority sorts first; counter breaks ties FIFO.
        heapq.heappush(
            self._heap, (-priority, next(self._counter), self._size, job_id, data or {})
        )
        self._size += 1

    # ------------------------------------------------------------------ get

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, _, job_id, data = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, data

    # ----------------------------------------------------------------- peek

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, _, job_id, data = self._heap[0]
        return job_id, data

    # --------------------------------------------------------------- helpers

    def __len__(self) -> int:
        return self._size

    @property
    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0