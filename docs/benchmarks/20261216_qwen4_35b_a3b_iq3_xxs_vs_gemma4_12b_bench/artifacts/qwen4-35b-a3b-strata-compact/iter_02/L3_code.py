"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal   (default)
    1 -> High
    2 -> Critical
"""

from __future__ import annotations

import heapq
import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Optional, Tuple

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

PRIORITY_NAMES = {
    PRIORITY_NORMAL: "normal",
    PRIORITY_HIGH: "high",
    PRIORITY_CRITICAL: "critical",
}


class InvalidPriorityError(ValueError):
    """Raised when a job is added with an unsupported priority level."""


@dataclass(frozen=True)
class Job:
    """A single queued job.

    ``sequence`` is a monotonically increasing counter used as a tie-breaker so
    that jobs sharing the same priority are dequeued in FIFO order.
    """

    name: str
    data: Dict[str, Any] = field(default_factory=dict)
    priority: int = PRIORITY_NORMAL
    sequence: int = 0
    job_id: int = 0

    @property
    def priority_name(self) -> str:
        return PRIORITY_NAMES.get(self.priority, f"unknown({self.priority})")

    def __repr__(self) -> str:  # compact, debug friendly
        return (
            f"Job(job_id={self.job_id}, name={self.name!r}, "
            f"priority={self.priority}, sequence={self.sequence})"
        )


class JobQueue:
    """Thread-safe priority job queue with FIFO tie-breaking."""

    def __init__(self, valid_priorities=None):
        self._valid_priorities = set(valid_priorities) if valid_priorities else {0, 1, 2}
        self._heap = []                      # list of (-priority, sequence, Job)
        self._counter = itertools.count()    # sequence numbers
        self._ids = itertools.count(1)       # job ids
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ core

    def add_job(
        self,
        name: str,
        data: Optional[Dict[str, Any]] = None,
        priority: int = PRIORITY_NORMAL,
    ) -> Job:
        """Enqueue a job.

        Args:
            name: Unique name/identifier for the job.
            data: Optional payload associated with the job.
            priority: 0 (normal, default), 1 (high), 2 (critical).

        Returns:
            The created ``Job``.
        """
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise InvalidPriorityError(f"priority must be an int, got {priority!r}")
        if priority not in self._valid_priorities:
            raise InvalidPriorityError(
                f"priority {priority!r} is invalid; expected one of "
                f"{sorted(self._valid_priorities)}"
            )

        with self._lock:
            seq = next(self._counter)
            job = Job(
                name=name,
                data=dict(data) if data is not None else {},
                priority=priority,
                sequence=seq,
                job_id=next(self._ids),
            )
            heapq.heappush(self._heap, (-priority, seq, job))
            return job

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Pop and return the highest priority job as ``(name, data)``.

        Returns ``None`` when the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None
            _neg_priority, _seq, job = heapq.heappop(self._heap)
            return job.name, job.data

    # ------------------------------------------------------------- helpers

    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the next job to be processed without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _neg_priority, _seq, job = self._heap[0]
            return job.name, job.data

    def get_next_job_object(self) -> Optional[Job]:
        """Pop and return the full ``Job`` object for the highest priority job."""
        with self._lock:
            if not self._heap:
                return None
            _neg_priority, _seq, job = heapq.heappop(self._heap)
            return job

    def add_job_object(self, name: str, data=None, priority: int = PRIORITY_NORMAL) -> Job:
        """Alias of ``add_job`` kept for symmetry with ``get_next_job_object``."""
        return self.add_job(name, data, priority=priority)

    def remove_job(self, job_id: int) -> bool:
        """Remove a specific job by id. Returns True if it was found and removed."""
        with self._lock:
            for index, (_neg_priority, _seq, job) in enumerate(self._heap):
                if job.job_id == job_id:
                    del self._heap[index]
                    heapq.heapify(self._heap)
                    return True
            return False

    def drain(self):
        """Remove and return every job in processing order."""
        with self._lock:
            ordered = sorted(self._heap)  # (-priority, sequence) ascending == processing order
            self._heap = []
            return [job for _neg_priority, _seq, job in ordered]

    def clear(self) -> None:
        """Discard all queued jobs."""
        with self._lock:
            self._heap = []

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def __bool__(self) -> bool:
        return not self.is_empty()

    def __iter__(self) -> Iterator[Job]:
        """Iterate over a snapshot of jobs in processing order (non-destructive)."""
        return iter(self.drain_snapshot())

    def drain_snapshot(self):
        with self._lock:
            return [job for _neg_priority, _seq, job in sorted(self._heap)]