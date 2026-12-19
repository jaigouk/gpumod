from __future__ import annotations

import heapq
import itertools
import threading
from typing import Optional


class JobQueue:
    """
    Priority-based job queue.

    - Higher priority jobs are processed first (2 = Critical > 1 = High > 0 = Normal).
    - Jobs with equal priority are processed in FIFO order.
    """

    PRIORITIES: dict[int, str] = {0: "normal", 1: "high", 2: "critical"}
    MIN_PRIORITY: int = 0
    MAX_PRIORITY: int = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """
        Enqueue a job.

        :param job_id: unique identifier for the job
        :param payload: job data / arguments
        :param priority: 0 = Normal (default), 1 = High, 2 = Critical
        """
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not (self.MIN_PRIORITY <= priority <= self.MAX_PRIORITY):
            raise ValueError(
                f"priority must be between {self.MIN_PRIORITY} "
                f"and {self.MAX_PRIORITY}, got {priority}"
            )

        with self._lock:
            # Lower numeric value in tuple -> popped later only if lower priority.
            # Heap is a MIN-heap, so negate priority to process highest first.
            entry = (-priority, next(self._counter), job_id, payload)
            heapq.heappush(self._heap, entry)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """
        Remove and return the highest-priority job as (job_id, payload).
        Returns None if the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = heapq.heappop(self._heap)
            return job_id, payload

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = self._heap[0]
            return job_id, payload

    def is_empty(self) -> bool:
        with self._lock:
            return not self._heap

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        return not self.is_empty()

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def drain(self) -> list[tuple[str, dict]]:
        """Return all jobs in processing order without executing them."""
        with self._lock:
            return [
                (job_id, payload)
                for _, _, job_id, payload in sorted(self._heap)
            ]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # ('critical', {'type': 'critical'})
    print(queue.get_next_job())  # ('high', {'type': 'high'})
    print(queue.get_next_job())  # ('normal', {'type': 'normal'})
    print(queue.get_next_job())  # None