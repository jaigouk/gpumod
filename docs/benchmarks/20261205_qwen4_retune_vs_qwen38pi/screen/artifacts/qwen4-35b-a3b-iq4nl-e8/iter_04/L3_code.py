from __future__ import annotations

import heapq
import itertools
from collections import deque
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical

    Higher priority jobs are processed first; jobs with equal priority
    are processed in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self, max_priority: int | None = None) -> None:
        # heap entries: (-priority, insertion_order, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0
        self._max_priority = max_priority

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate_priority(self, priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            try:
                priority = int(priority)
            except (TypeError, ValueError):
                raise TypeError(
                    f"priority must be an integer, got {type(priority).__name__}"
                )
        if self._max_priority is not None and priority > self._max_priority:
            raise ValueError(
                f"priority {priority} exceeds maximum allowed ({self._max_priority})"
            )
        return priority

    def _validate_job(self, job_id: Any, payload: Any) -> tuple[str, dict]:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("job payload must be a dict")
        return job_id, payload

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> str:
        """Add a job to the queue with an optional priority (default=0)."""
        job_id, payload = self._validate_job(job_id, data)
        priority = self._validate_priority(priority)

        # insertion counter keeps FIFO order stable for equal priorities
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_id, payload),
        )
        self._size += 1
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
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

    def process_next(self, handler=None) -> tuple[str, dict] | None:
        """Pop the next job and optionally dispatch it to a handler."""
        job = self.get_next_job()
        if job is None:
            return None
        job_id, payload = job
        if handler is not None:
            handler(job_id, payload)
        return job

    def process_all(self, handler=None) -> list[tuple[str, dict]]:
        """Process every job in priority order, returning processed jobs."""
        processed: list[tuple[str, dict]] = []
        while True:
            job = self.process_next(handler)
            if job is None:
                break
            processed.append(job)
        return processed

    def remove_job(self, job_id: str) -> bool:
        """Remove a pending job by id. Returns True if found and removed."""
        for index, entry in enumerate(self._heap):
            if entry[2] == job_id:
                self._heap.pop(index)
                heapq.heapify(self._heap)
                self._size -= 1
                return True
        return False

    def jobs_by_priority(self, priority: int) -> list[tuple[str, dict]]:
        """Jobs currently queued at a given priority, in FIFO order."""
        priority = self._validate_priority(priority)
        return [
            (job_id, payload)
            for neg_prio, _, job_id, payload in sorted(
                (e for e in self._heap if -e[0] == priority),
                key=lambda e: e[1],
            )
        ]

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __contains__(self, job_id: object) -> bool:
        return any(entry[2] == job_id for entry in self._heap)

    def __iter__(self):
        """Iterate over a snapshot of jobs in processing order."""
        for _, _, job_id, payload in sorted(
            self._heap, key=lambda e: (e[0], e[1])
        ):
            yield job_id, payload

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})

    print([queue.get_next_job() for _ in range(len(queue))])
    # [('critical', ...), ('high', ...), ('normal', ...), ('normal-2', ...)]