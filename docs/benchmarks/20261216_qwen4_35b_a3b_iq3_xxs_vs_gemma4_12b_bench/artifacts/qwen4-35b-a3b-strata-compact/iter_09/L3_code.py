from __future__ import annotations

import heapq
import itertools
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=False)
class Job:
    """A single unit of work in the queue."""

    job_id: str
    payload: dict
    priority: int = 0
    sequence: int = field(default=0, compare=False)

    def as_tuple(self) -> tuple[str, dict]:
        return self.job_id, self.payload


class JobQueue:
    """
    Priority-based job queue.

    Priority levels:
        0 -> Normal  (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first. Jobs sharing the same
    priority are processed in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    VALID_PRIORITIES = frozenset({NORMAL, HIGH, CRITICAL})

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, Job]] = []
        self._counter = itertools.count()
        self._lock = threading.Lock()
        self._index: dict[str, Job] = {}

    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> Job:
        """
        Enqueue a job.

        :param job_id:  unique identifier for the job
        :param payload: job data (dict)
        :param priority: 0 = normal (default), 1 = high, 2 = critical
        :return: the queued Job
        """
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if priority not in self.VALID_PRIORITIES:
            raise ValueError(
                f"priority must be one of {sorted(self.VALID_PRIORITIES)}, got {priority!r}"
            )

        job = Job(job_id=str(job_id), payload=dict(payload), priority=int(priority),
                  sequence=next(self._counter))

        with self._lock:
            if job_id in self._index:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._index[job_id] = job
            # (priority DESC via negation, insertion order ASC, job)
            heapq.heappush(self._heap, (-job.priority, job.sequence, job))

        return job

    # ------------------------------------------------------------------ #

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Remove and return the highest priority job as (job_id, payload).
        Returns None when the queue is empty.
        """
        with self._lock:
            if not self._heap:
                return None
            _, _, job = heapq.heappop(self._heap)
            self._index.pop(job.job_id, None)
        return job.as_tuple()

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job = self._heap[0]
        return job.as_tuple()

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. Returns True if it existed."""
        with self._lock:
            job = self._index.pop(job_id, None)
            if job is None:
                return False
            self._heap = [
                item for item in self._heap if item[2] is not job
            ]
            heapq.heapify(self._heap)
            return True

    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def drain(self) -> list[tuple[str, dict]]:
        """Pop every job in priority order."""
        return [self.get_next_job() for _ in range(len(self))]

    def __repr__(self) -> str:  # pragma: no cover
        with self._lock:
            return f"JobQueue(size={len(self._heap)})"