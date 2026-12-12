from __future__ import annotations

import heapq
from typing import Any


class JobQueue:
    """
    Priority job queue.

    - Higher priority jobs are dequeued first.
    - Jobs with equal priority are dequeued in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # heap entries: (-priority, insertion_seq, job_id, data)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq: int = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` wins; ties broken FIFO."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")

        heapq.heappush(self._heap, (-priority, self._seq, job_id, data))
        self._seq += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def peek(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        return (self._heap[0][2], self._heap[0][3])

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by id. Returns True if found."""
        for i, entry in enumerate(self._heap):
            if entry[2] == job_id:
                self._heap.pop(i)
                heapq.heapify(self._heap)
                return True
        return False

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Snapshot of the queue in dequeue order: (job_id, data, priority)."""
        return [
            (job_id, data, -neg_priority)
            for neg_priority, _seq, job_id, data in sorted(self._heap)
        ]

    def clear(self) -> None:
        self._heap.clear()
        self._seq = 0

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self)}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # ("critical", {"type": "critical"})
    print(queue.get_next_job())  # ("high", {"type": "high"})
    print(queue.get_next_job())  # ("normal", {"type": "normal"})
    print(queue.get_next_job())  # None