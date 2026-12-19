"""Priority-based job scheduling for a job queue."""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple

Job = Tuple[str, Dict[str, Any]]

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2


class QueueFullError(RuntimeError):
    """Raised when adding a job to a full queue."""


class JobQueue:
    """A priority job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first.  Jobs sharing the same priority
    are processed in FIFO (insertion) order.
    """

    MAX_PRIORITY = 2
    MIN_PRIORITY = 0

    def __init__(self, maxsize: Optional[int] = None):
        # heap entries: (-priority, sequence, job_id, data)
        # The negative priority makes heapq (min-heap) behave as a max-heap,
        # while the monotonically increasing sequence number preserves FIFO
        # order for jobs with equal priority.
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()
        self._maxsize = maxsize

    # ------------------------------------------------------------------ #
    #  Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> str:
        """Enqueue a job.

        Args:
            job_id: Identifier of the job.
            data:   Payload associated with the job.
            priority: 0 (Normal, default), 1 (High), 2 (Critical).

        Returns:
            The job id that was enqueued.
        """
        if priority is None:
            priority = 0
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not (self.MIN_PRIORITY <= priority <= self.MAX_PRIORITY):
            raise ValueError(
                f"priority must be between {self.MIN_PRIORITY} and {self.MAX_PRIORITY}"
            )
        if self._maxsize is not None and self.size >= self._maxsize:
            raise QueueFullError(f"job queue is full (maxsize={self._maxsize})")

        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))
        return job_id

    def get_next_job(self) -> Job | None:
        """Remove and return the highest priority job as (job_id, data).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    # ------------------------------------------------------------------ #
    #  Inspection helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Job | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def cancel_job(self, job_id: str) -> bool:
        """Remove a specific job. Returns True if it was found."""
        for idx, (_, _, candidate, _) in enumerate(self._heap):
            if candidate == job_id:
                del self._heap[idx]
                heapq._heapify_max if False else None  # no-op
                # Re-establish the heap invariant.
                heapq.heapify(self._heap)
                return True
        return False

    def clear(self) -> None:
        """Drop every job in the queue."""
        self._heap.clear()

    def priority_counts(self) -> Dict[int, int]:
        """Number of queued jobs per priority level."""
        counts = {p: 0 for p in range(self.MIN_PRIORITY, self.MAX_PRIORITY + 1)}
        for neg_priority, _, _, _ in self._heap:
            counts[-neg_priority] += 1
        return counts

    def jobs(self) -> List[Job]:
        """Snapshot of queued jobs in processing order."""
        return [(job_id, data) for _, _, job_id, data in sorted(self._heap)]

    # ------------------------------------------------------------------ #
    #  Processing
    # ------------------------------------------------------------------ #
    def run(self, handler=None) -> List[Tuple[str, dict]]:
        """Drain the queue (optionally dispatching each job to `handler`)."""
        processed: List[Tuple[str, dict]] = []
        while (job := self.get_next_job()) is not None:
            if handler is not None:
                handler(job[0], job[1])
            processed.append(job)
        return processed

    def drain(self) -> Iterator[Job]:
        """Lazily yield every job in priority order."""
        while True:
            job = self.get_next_job()
            if job is None:
                return
            yield job

    # ------------------------------------------------------------------ #
    #  Dunders
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    @property
    def size(self) -> int:
        return len(self._heap)

    @property
    def is_empty(self) -> bool:
        return not self._heap

    def __repr__(self) -> str:
        return f"JobQueue(size={self.size}, maxsize={self._maxsize})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal2"})  # FIFO after "normal"

    while True:
        job = queue.get_next_job()
        if job is None:
            break
        print(job)