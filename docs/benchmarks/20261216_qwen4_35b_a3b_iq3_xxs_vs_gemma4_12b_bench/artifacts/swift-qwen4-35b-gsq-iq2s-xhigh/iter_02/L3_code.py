from __future__ import annotations

import heapq
from typing import Any


class JobQueue:
    """Priority job queue: higher priority first, FIFO within equal priority."""

    PRIORITY_NORMAL = 0
    PRIORITY_HIGH = 1
    PRIORITY_CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []  # (-priority, seq, id, payload)
        self._seq: int = 0

    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict | None = None, priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        payload = dict(payload) if payload else {}
        heapq.heappush(self._heap, (-priority, self._seq, job_id, payload))
        self._seq += 1

    # ------------------------------------------------------------------ #
    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        for entry in self._heap:
            if entry[2] == job_id:
                self._heap.remove(entry)
                heapq.heapify(self._heap)
                return True
        return False

    def has_priority(self, priority: int) -> bool:
        return any(-entry[0] == priority for entry in self._heap)

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Snapshot of queued jobs in processing order."""
        return [
            (job_id, dict(payload), -entry[0])
            for entry in sorted(self._heap)
            for _, _, job_id, payload in (entry,)
        ]

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def clear(self) -> None:
        self._heap.clear()
        self._seq = 0

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={len(self)})"