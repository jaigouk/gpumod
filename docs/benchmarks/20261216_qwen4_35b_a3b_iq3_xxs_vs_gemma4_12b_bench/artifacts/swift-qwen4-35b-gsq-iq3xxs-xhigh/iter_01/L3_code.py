from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first; jobs with equal priority
    are returned in FIFO insertion order.
    """

    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []  # (-priority, seq, job_id, data)
        self._counter = itertools.count()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if not 0 <= priority <= self.MAX_PRIORITY:
            raise ValueError(f"priority must be between 0 and {self.MAX_PRIORITY}")

        with self._lock:
            heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, data = heapq.heappop(self._heap)
            return job_id, data

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            for index, entry in enumerate(self._heap):
                if entry[2] == job_id:
                    heapq.heappop  # keep heap valid
                    self._heap[index] = self._heap[-1]
                    self._heap.pop()
                    heapq.heapify(self._heap)
                    return True
            return False

    # ------------------------------------------------------------- helpers

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Snapshot ordered by processing order: (job_id, data, priority)."""
        ordered = sorted(self._heap, key=lambda e: (e[0], e[1]))
        return [(job_id, data, -neg) for neg, _, job_id, data in ordered]

    def drain(self, handler=None) -> list[tuple[str, dict]]:
        """Pop every job in processing order, optionally dispatching each."""
        out = []
        while True:
            job = self.get_next_job()
            if job is None:
                return out
            out.append(job)
            if handler is not None:
                handler(job[0], job[1])