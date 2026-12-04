from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Dict, List, Optional, Tuple


class JobQueue:
    """
    Priority-based job scheduling queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical

    Jobs are popped highest priority first; jobs sharing the same priority
    are served in the order they were added (FIFO).
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    __slots__ = ("_heap", "_counter", "_size", "_handlers", "_total_priority")

    def __init__(self) -> None:
        # Each entry: (-priority, seq, job_id, payload)
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter: itertools.count[int] = itertools.count()
        self._size: int = 0
        self._handlers: Dict[Any, Callable[[Dict[str, Any]], Any]] = {}
        self._total_priority: int = 0  # number of non-normal (priority != 0) jobs

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = 0,
    ) -> None:
        """Enqueue a job with an optional priority (default 0 = Normal)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an integer")

        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_id, payload),
        )
        self._size += 1
        if priority != self.NORMAL:
            self._total_priority += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        Remove and return the highest priority pending job as (job_id, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None

        _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        if -_neg_priority != self.NORMAL:
            self._total_priority -= 1
        return job_id, payload

    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, payload = self._heap[0]
        return job_id, payload

    def process_next(self) -> Optional[Any]:
        """Pop the next job and run its registered handler, if any."""
        job = self.get_next_job()
        if job is None:
            return None
        job_id, payload = job
        handler = self._handlers.get(payload.get("type"))
        return handler(payload) if handler else (job_id, payload)

    def process_all(self) -> List[Any]:
        """Process every job in priority order until the queue is empty."""
        results: List[Any] = []
        while self._heap:
            results.append(self.process_next())
        return results

    def register_handler(
        self, job_type: Any, handler: Callable[[Dict[str, Any]], Any]
    ) -> None:
        self._handlers[job_type] = handler

    # ------------------------------------------------------------------ #
    # Introspection helpers
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0
        self._total_priority = 0

    def stats(self) -> Dict[str, Any]:
        """Counts of pending jobs per priority level (descending priority)."""
        counts: Dict[int, int] = {}
        for neg_priority, _seq, _job_id, _payload in self._heap:
            level = -neg_priority
            counts[level] = counts.get(level, 0) + 1
        return {
            "total": self._size,
            "normal": counts.get(self.NORMAL, 0),
            "high": counts.get(self.HIGH, 0),
            "critical": counts.get(self.CRITICAL, 0),
            "non_normal": self._total_priority,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={self._size}, {self.stats()})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})

    print(queue.stats())
    while not queue.is_empty():
        print(queue.get_next_job())