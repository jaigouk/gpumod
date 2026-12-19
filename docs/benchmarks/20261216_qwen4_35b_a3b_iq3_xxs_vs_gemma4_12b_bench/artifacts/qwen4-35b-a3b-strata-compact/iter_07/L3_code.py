from __future__ import annotations

import heapq
import itertools
from typing import Optional


class JobQueue:
    """
    Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority values are processed first.
    Jobs sharing the same priority are served in FIFO insertion order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq = itertools.count()  # monotonically increasing tie-breaker
        self._size = 0

    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Enqueue a job with an optional priority (default 0)."""
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")

        entry: tuple[int, int, str, dict] = (-priority, next(self._seq), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return (job_id, payload) of the highest priority job."""
        if not self._heap:
            return None

        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None

        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str, priority: Optional[int] = None) -> bool:
        """
        Remove a specific job by id. If priority is given it must match.
        Returns True if a job was removed.
        """
        for index, entry in enumerate(self._heap):
            if entry[2] != job_id:
                continue
            if priority is not None and entry[0] != -priority:
                return False

            heapq.heappushpop(self._heap, entry) if index else None
            # rebuild-free removal: replace with sentinel then sift
            del self._heap[index]
            heapq._siftup(self._heap, index) if index < len(self._heap) else None
            self._size -= 1
            return True

        return False

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def __repr__(self) -> str:
        return f"<JobQueue size={self._size}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})

    print(queue.get_next_job())    # ('critical', ...)
    print(queue.get_next_job())    # ('high', ...)
    print(queue.get_next_job())    # ('normal', ...)
    print(queue.get_next_job())    # ('normal-2', ...)
    print(queue.get_next_job())    # None