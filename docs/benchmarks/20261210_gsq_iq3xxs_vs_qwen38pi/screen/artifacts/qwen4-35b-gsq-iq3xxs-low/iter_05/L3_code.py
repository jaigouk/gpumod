import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue with FIFO ordering within equal priorities."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()  # tie-breaker preserving insertion order
        self._size = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Enqueue a job with the given priority (higher = sooner)."""
        if priority < 0:
            raise ValueError("priority must be >= 0")
        heapq.heappush(
            self._heap, (-priority, next(self._counter), job_id, payload)
        )
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def peek(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return self._size

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0