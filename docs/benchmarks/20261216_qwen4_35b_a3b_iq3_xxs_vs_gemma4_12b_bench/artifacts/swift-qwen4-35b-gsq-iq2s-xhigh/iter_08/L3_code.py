from __future__ import annotations

import heapq
from typing import Any, Dict, Iterator, Optional, Tuple

Priority = int


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = Normal, 1 = High, 2 = Critical.
    Higher priority jobs are processed first; ties keep FIFO order.
    """

    def __init__(self, max_priority: int = 2) -> None:
        self._heap: list[Tuple[int, int, str, Dict[str, Any]]] = []
        self._max_priority = max_priority
        self._seq = 0
        self._size = 0

    def add_job(self, job_id: str, payload: Optional[Dict[str, Any]] = None,
                priority: Priority = 0) -> None:
        if not 0 <= priority <= self._max_priority:
            raise ValueError(
                f"priority must be between 0 and {self._max_priority}, got {priority}"
            )
        # negated priority so heapq yields highest priority first;
        # _seq breaks ties by insertion order (FIFO).
        heapq.heappush(self._heap, (-priority, self._seq, job_id, dict(payload or {})))
        self._seq += 1
        self._size += 1

    def peek_next_job(self) -> Tuple[str, Dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, dict(payload)

    def get_next_job(self) -> Tuple[str, Dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        for entry in self._heap:
            if entry[2] == job_id:
                self._heap.remove(entry)
                heapq.heapify(self._heap)
                self._size -= 1
                return True
        return False

    def drain(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        while self._heap:
            yield self.get_next_job()

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return bool(self._heap)


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while queue:
        print(queue.get_next_job())
    print(queue.get_next_job())  # None