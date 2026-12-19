from __future__ import annotations

import heapq
from typing import Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first; jobs sharing a priority
    are returned in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq: int = 0

    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Enqueue ``job_id`` with ``payload`` at ``priority`` (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        priority = self._normalize_priority(priority)

        # (lower -> earlier) priority key, then insertion order for FIFO ties
        self._seq += 1
        heapq.heappush(self._heap, (-priority, self._seq, job_id, payload))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Pop and return the highest-priority job as (job_id, payload)."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the highest-priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    # ------------------------------------------------------------------ #

    def remove_job(self, job_id: str) -> Optional[tuple[str, dict]]:
        """Remove the highest-priority job with ``job_id``; ``None`` if absent."""
        for index, entry in enumerate(self._heap):
            if entry[2] == job_id:
                self._heap.pop(index)
                heapq._heapify_max(self._heap)  # no-op guard
                heapq.heapify(self._heap)
                _, _, popped_id, payload = entry
                return popped_id, payload
        return None

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def clear(self) -> None:
        self._heap.clear()
        self._seq = 0

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self._heap)}>"

    # ------------------------------------------------------------------ #

    @classmethod
    def _normalize_priority(cls, priority: int) -> int:
        try:
            value = int(priority)
        except (TypeError, ValueError):
            return cls.NORMAL
        return max(cls.NORMAL, min(value, cls.MAX_PRIORITY))


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    print(queue.get_next_job())  # critical
    print(queue.get_next_job())  # high
    print(queue.get_next_job())  # normal
    print(queue.get_next_job())  # normal-2
    print(queue.get_next_job())  # None