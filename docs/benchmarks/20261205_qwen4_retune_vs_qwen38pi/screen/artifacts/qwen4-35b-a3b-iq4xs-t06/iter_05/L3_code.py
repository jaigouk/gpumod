from __future__ import annotations

import heapq
import threading
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are dequeued first; jobs sharing the same priority
    are dequeued in FIFO (insertion) order.
    """

    PRIORITIES: dict[str, int] = {
        "normal": 0,
        "high": 1,
        "critical": 2,
    }

    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self, jobs: list[tuple[str, dict, int]] | None = None) -> None:
        # Each heap entry: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0
        self._lock = threading.RLock()
        self._by_id: dict[str, tuple[int, str, dict]] = {}

        for job_id, payload, priority in jobs or []:
            self.add_job(job_id, payload, priority=priority)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < JobQueue.MIN_PRIORITY or priority > JobQueue.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between {JobQueue.MIN_PRIORITY} "
                f"and {JobQueue.MAX_PRIORITY}, got {priority}"
            )
        return priority

    def _push(self, job_id: str, payload: dict, priority: int) -> None:
        entry = (-priority, self._counter, job_id, payload)
        self._counter += 1
        heapq.heappush(self._heap, entry)
        self._by_id[job_id] = (priority, job_id, payload)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Add a job with an optional priority (default 0 = Normal)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        priority = self._normalize_priority(priority)

        with self._lock:
            if job_id in self._by_id:
                self.remove_job(job_id)  # re-queue with new priority
            self._push(job_id, payload, priority)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return (job_id, payload) of the highest priority job, or None."""
        with self._lock:
            while self._heap:
                neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
                if self._by_id.get(job_id) is None:
                    continue  # stale entry (job was cancelled)
                del self._by_id[job_id]
                return job_id, payload
        return None

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        with self._lock:
            while self._heap:
                neg_priority, _seq, job_id, payload = self._heap[0]
                if self._by_id.get(job_id) is None:
                    heapq.heappop(self._heap)
                    continue
                return job_id, payload
        return None

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. Returns True if it was removed."""
        with self._lock:
            if job_id not in self._by_id:
                return False
            del self._by_id[job_id]
            self._heap = [e for e in self._heap if e[2] != job_id]
            heapq.heapify(self._heap)
            return True

    def set_priority(self, job_id: str, priority: int) -> bool:
        """Change the priority of a pending job."""
        priority = self._normalize_priority(priority)
        with self._lock:
            if job_id not in self._by_id:
                return False
            _, _, payload = self._by_id.pop(job_id)
            self._heap = [e for e in self._heap if e[2] != job_id]
            heapq.heapify(self._heap)
            self._push(job_id, payload, priority)
            return True

    def process_all(self, handler) -> list[Any]:
        """Drain the queue in priority order, applying `handler(job_id, payload)`."""
        results = []
        while True:
            job = self.get_next_job()
            if job is None:
                break
            results.append(handler(job[0], job[1]))
        return results

    def jobs_by_priority(self) -> dict[int, list[tuple[str, dict]]]:
        """Snapshot of pending jobs grouped by priority (highest first)."""
        with self._lock:
            grouped: dict[int, list[tuple[str, dict]]] = {}
            for neg_priority, _seq, job_id, payload in sorted(self._heap):
                if self._by_id.get(job_id) is None:
                    continue
                grouped.setdefault(-neg_priority, []).append((job_id, payload))
            return grouped

    # ------------------------------------------------------------------ #
    # Dunder helpers
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        with self._lock:
            return len(self._by_id)

    def __bool__(self) -> bool:
        return len(self) > 0

    def is_empty(self) -> bool:
        return len(self) == 0

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._by_id

    def __iter__(self):
        """Iterate over a copy of the queue in dequeue order (non-destructive)."""
        with self._lock:
            snapshot = sorted(self._heap)
        for _neg_priority, _seq, job_id, payload in snapshot:
            yield job_id, payload

    def __repr__(self) -> str:  # pragma: no cover
        with self._lock:
            return f"<JobQueue size={len(self._by_id)}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    order = []
    while (job := queue.get_next_job()) is not None:
        order.append(job[0])

    assert order == ["critical", "high", "normal"], order
    print(order)