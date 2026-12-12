from __future__ import annotations

import heapq
from typing import Optional

# Priority levels
NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """
    Priority-based job queue.

    - Higher priority jobs are dequeued first.
    - Jobs with equal priority keep FIFO (insertion) order.
    """

    NORMAL = NORMAL
    HIGH = HIGH
    CRITICAL = CRITICAL

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0
        self._size: int = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: Optional[dict] = None,
        priority: int = 0,
    ) -> str:
        """Add a job with an optional priority (default 0 = Normal)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        entry = (-priority, self._counter, job_id, payload)
        self._counter += 1
        heapq.heappush(self._heap, entry)
        self._size += 1
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload)."""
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

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def add_normal_job(self, job_id: str, payload: Optional[dict] = None) -> str:
        return self.add_job(job_id, payload, priority=NORMAL)

    def add_high_job(self, job_id: str, payload: Optional[dict] = None) -> str:
        return self.add_job(job_id, payload, priority=HIGH)

    def add_critical_job(self, job_id: str, payload: Optional[dict] = None) -> str:
        return self.add_job(job_id, payload, priority=CRITICAL)

    def drain(self) -> list[tuple[str, dict]]:
        """Pop every job in scheduling order."""
        jobs: list[tuple[str, dict]] = []
        while self._heap:
            jobs.append(self.get_next_job())  # type: ignore[return-value]
        return jobs

    def jobs(self) -> list[tuple[str, dict]]:
        """Snapshot of pending jobs in scheduling order (queue not modified)."""
        return [(job_id, payload) for _, _, job_id, payload in sorted(self._heap)]

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())   # ('critical', {'type': 'critical'})
    print(queue.get_next_job())   # ('high', {'type': 'high'})
    print(queue.get_next_job())   # ('normal', {'type': 'normal'})
    print(queue.get_next_job())   # None