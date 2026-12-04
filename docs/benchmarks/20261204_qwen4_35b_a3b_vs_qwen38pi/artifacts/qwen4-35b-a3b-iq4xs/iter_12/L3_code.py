from __future__ import annotations

import heapq
import itertools
from collections import Counter
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority: 0 = Normal, 1 = High, 2 = Critical (higher == sooner).
    Equal priority jobs are served in FIFO order.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, job_id, data)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq: itertools.count[int] = itertools.count()
        self._index: dict[str, tuple[int, int]] = {}   # job_id -> (-priority, seq)
        self._counts: Counter[int] = Counter()
        self._max_priority: int = self.NORMAL

    # ------------------------------ producers ------------------------------
    def add_job(
        self,
        job_id: str,
        data: dict[str, Any] | None = None,
        priority: int = 0,
    ) -> str:
        """Enqueue `job_id` with payload `data` at `priority` (default 0)."""
        if job_id in self._index:
            raise ValueError(f"duplicate job id: {job_id!r}")

        priority = int(priority)
        key = (-priority, next(self._seq))          # seq keeps FIFO stable
        heapq.heappush(self._heap, (*key, job_id, dict(data or {})))
        self._index[job_id] = key
        self._counts[priority] += 1
        if priority > self._max_priority:
            self._max_priority = priority
        return job_id

    # ------------------------------ consumers ------------------------------
    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the (job_id, data) of the highest-priority job."""
        while self._heap:
            neg_prio, seq, job_id, data = heapq.heappop(self._heap)
            key = self._index.get(job_id)
            if key is None or key != (neg_prio, seq):
                continue                             # stale / removed entry
            del self._index[job_id]
            self._counts[-neg_prio] -= 1
            return job_id, data
        return None

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        while self._heap:
            neg_prio, seq, job_id, data = self._heap[0]
            key = self._index.get(job_id)
            if key is None or key != (neg_prio, seq):
                heapq.heappop(self._heap)
                continue
            return job_id, data
        return None

    def remove_job(self, job_id: str) -> bool:
        """Drop a pending job (lazy deletion). True if it was pending."""
        return self._index.pop(job_id, None) is not None

    # ------------------------------- helpers -------------------------------
    def __len__(self) -> int:
        return len(self._index)

    def is_empty(self) -> bool:
        return not self._index

    def clear(self) -> None:
        self._heap.clear()
        self._index.clear()
        self._counts.clear()
        self._max_priority = self.NORMAL

    def jobs_by_priority(self) -> dict[int, int]:
        """Pending job count per priority level."""
        return {p: c for p, c in sorted(self._counts.items()) if c > 0}

    def priority_of(self, job_id: str) -> int | None:
        key = self._index.get(job_id)
        return -key[0] if key else None

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self)} by_priority={self.jobs_by_priority()}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=JobQueue.NORMAL)
    queue.add_job("critical", {"type": "critical"}, priority=JobQueue.CRITICAL)
    queue.add_job("high", {"type": "high"}, priority=JobQueue.HIGH)
    queue.add_job("high2", {"type": "high"}, priority=JobQueue.HIGH)

    while (job := queue.get_next_job()) is not None:
        print(job)   # critical -> high -> high2 -> normal