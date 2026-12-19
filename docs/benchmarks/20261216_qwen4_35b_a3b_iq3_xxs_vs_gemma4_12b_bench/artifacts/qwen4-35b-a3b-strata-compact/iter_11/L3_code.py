from __future__ import annotations

import heapq
import itertools
from typing import Iterator, Mapping, Optional, Tuple


class QueueFullError(RuntimeError):
    """Raised when adding a job to a bounded queue that has no capacity left."""


class JobQueue:
    """
    Priority-based job queue.

    * Higher priority jobs are processed first (2 = Critical, 1 = High, 0 = Normal).
    * Jobs with the same priority are processed in FIFO (insertion) order.
    * add_job / get_next_job are O(log n); peek, len, is_empty are O(1)/O(1).
    """

    # --- priority levels -------------------------------------------------
    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    MIN_PRIORITY = NORMAL
    MAX_PRIORITY = CRITICAL
    PRIORITIES = (NORMAL, HIGH, CRITICAL)

    # Heap entry: (-priority, insertion_sequence, job_id, payload)
    _Entry = Tuple[int, int, str, dict]

    def __init__(self, maxsize: Optional[int] = None) -> None:
        if maxsize is not None and maxsize <= 0:
            raise ValueError("maxsize must be a positive integer or None")
        self._maxsize = maxsize
        self._heap: list[JobQueue._Entry] = []
        self._seq = itertools.count()
        self._added = 0
        self._processed = 0

    # ------------------------------------------------------------------ #
    # Validation helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def _validate_priority(cls, priority: int) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not (cls.MIN_PRIORITY <= priority <= cls.MAX_PRIORITY):
            raise ValueError(
                f"priority must be between {cls.MIN_PRIORITY} and "
                f"{cls.MAX_PRIORITY} (0=Normal, 1=High, 2=Critical), got {priority}"
            )
        return int(priority)

    @staticmethod
    def _validate_job(job_id: str, payload: dict) -> None:
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """
        Enqueue a job.

        :param job_id:  unique identifier of the job
        :param payload: dictionary of job data
        :param priority: 0 (Normal, default), 1 (High) or 2 (Critical)
        """
        self._validate_job(job_id, payload)
        priority = self._validate_priority(priority)

        if self._maxsize is not None and len(self._heap) >= self._maxsize:
            raise QueueFullError(f"job queue is full (maxsize={self._maxsize})")

        # Negated priority + monotonic sequence => higher priority first,
        # FIFO preserved for equal priorities.
        heapq.heappush(self._heap, (-priority, next(self._seq), job_id, payload))
        self._added += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Remove and return the highest priority job as ``(job_id, payload)``,
        or ``None`` when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._processed += 1
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the job that would be dequeued next without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def peek_priority(self) -> Optional[int]:
        """Return the priority of the next job, or None if empty."""
        if not self._heap:
            return None
        return -self._heap[0][0]

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def maxsize(self) -> Optional[int]:
        return self._maxsize

    @property
    def stats(self) -> dict:
        return {
            "size": len(self._heap),
            "added": self._added,
            "processed": self._processed,
            "by_priority": self._counts_by_priority(),
        }

    def _counts_by_priority(self) -> dict[int, int]:
        counts = {p: 0 for p in self.PRIORITIES}
        for entry in self._heap:
            counts[-entry[0]] += 1
        return counts

    def jobs(self) -> list[tuple[str, dict]]:
        """Jobs in the exact order they would be processed (non-destructive)."""
        return [(job_id, payload) for _, _, job_id, payload in sorted(self._heap)]

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        return iter(self.jobs())

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(size={len(self._heap)}, "
            f"maxsize={self._maxsize}, by_priority={self._counts_by_priority()})"
        )


# ---------------------------------------------------------------------- #
# Demo
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})  # default priority=0
    queue.add_job("critical-2", {"type": "critical-2"}, priority=JobQueue.CRITICAL)

    print(queue.jobs())
    # [('critical', {...}), ('critical-2', {...}), ('high', {...}),
    #  ('normal', {...}), ('normal-2', {...})]

    print(queue.get_next_job())   # ('critical', {'type': 'critical'})
    print(queue.get_next_job())   # ('critical-2', {'type': 'critical-2'})
    print(queue.get_next_job())   # ('high', {'type': 'high'})

    print(queue.stats)            # remaining: 2 normal jobs, FIFO order
    print(queue.get_next_job())   # ('normal', {'type': 'normal'})
    print(queue.get_next_job())   # ('normal-2', {'type': 'normal'})
    print(queue.get_next_job())   # None (empty queue)