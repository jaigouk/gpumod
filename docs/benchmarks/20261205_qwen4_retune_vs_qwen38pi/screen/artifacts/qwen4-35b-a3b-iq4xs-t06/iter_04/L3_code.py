from __future__ import annotations

import heapq
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = ["JobQueue", "Job"]


class Job:
    """Internal record describing a queued job."""

    __slots__ = ("name", "payload", "priority", "sequence")

    def __init__(self, name: str, payload: Dict[str, Any],
                 priority: int, sequence: int) -> None:
        self.name = name
        self.payload = payload
        self.priority = priority
        self.sequence = sequence

    def __repr__(self) -> str:  # pragma: no cover
        return (f"Job(name={self.name!r}, priority={self.priority}, "
                f"sequence={self.sequence})")


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first.  Jobs that share the same
    priority are returned in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self, jobs: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
                 priorities: Optional[List[int]] = None) -> None:
        # Heap entries: (-priority, sequence, Job)
        self._heap: List[Tuple[int, int, Job]] = []
        self._counter: int = 0

        if jobs:
            for index, (name, payload) in enumerate(jobs):
                priority = NORMAL
                if priorities and index < len(priorities):
                    priority = priorities[index]
                self.add_job(name, payload, priority=priority)

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, name: str,
                payload: Optional[Dict[str, Any]] = None,
                priority: int = NORMAL) -> Job:
        """Add a job.  Higher `priority` values are processed sooner."""
        if not isinstance(name, str):
            raise TypeError("job name must be a string")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an integer")
        if payload is not None and not isinstance(payload, dict):
            raise TypeError("payload must be a dict or None")

        job = Job(name, dict(payload or {}), priority, self._counter)
        self._counter += 1
        heapq.heappush(self._heap, (-priority, job.sequence, job))
        return job

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Remove and return the highest priority job as (name, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, job = heapq.heappop(self._heap)
        return job.name, job.payload

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        job = self._heap[0][2]
        return job.name, job.payload

    def process(self, handler: Callable[[str, Dict[str, Any]], Any]) -> List[Any]:
        """Drain the queue, passing each job to `handler`."""
        results: List[Any] = []
        while self._heap:
            name, payload = self.get_next_job()
            results.append(handler(name, payload))
        return results

    def clear(self) -> None:
        self._heap.clear()
        self._counter = 0

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Iterate over jobs in processing order (queue is not consumed)."""
        for _, _, job in sorted(self._heap, key=lambda e: (-e[0], e[1])):
            yield job.name, job.payload

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={len(self._heap)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)