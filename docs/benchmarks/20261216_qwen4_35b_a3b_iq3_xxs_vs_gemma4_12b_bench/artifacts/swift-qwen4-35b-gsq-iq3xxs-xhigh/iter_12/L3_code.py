from __future__ import annotations

import heapq
from typing import Any

NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """Priority-based job queue with FIFO ordering within equal priorities."""

    PRIORITIES = (NORMAL, HIGH, CRITICAL)

    def __init__(self) -> None:
        # entries: (-priority, sequence, name, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq = 0
        self._size = 0

    def add_job(self, name: str, payload: dict[str, Any], priority: int = NORMAL) -> None:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if priority not in self.PRIORITIES:
            raise ValueError(f"priority must be one of {self.PRIORITIES}")
        if not isinstance(name, str):
            raise TypeError("name must be a str")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        heapq.heappush(self._heap, (-priority, self._seq, name, payload))
        self._seq += 1
        self._size += 1

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, name, payload = heapq.heappop(self._heap)
        self._size -= 1
        return name, payload

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, name, payload = self._heap[0]
        return name, payload

    def remove_job(self, name: str) -> bool:
        for i, (_, _, n, _) in enumerate(self._heap):
            if n == name:
                heapq.heappop(self._heap)
                self._size -= 1
                return True
        return False

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0