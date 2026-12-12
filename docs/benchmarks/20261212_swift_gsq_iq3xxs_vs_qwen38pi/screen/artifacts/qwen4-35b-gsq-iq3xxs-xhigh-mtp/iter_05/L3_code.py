from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Dict, Optional, Tuple

# --- Priority levels -------------------------------------------------------
PRIORITY_NORMAL: int = 0     # default
PRIORITY_HIGH: int = 1
PRIORITY_CRITICAL: int = 2

PRIORITY_LEVELS: Tuple[int, ...] = (PRIORITY_NORMAL, PRIORITY_HIGH, PRIORITY_CRITICAL)

JobId = str
Payload = Dict[str, Any]


class InvalidPriorityError(ValueError):
    """Raised when a priority outside the supported range is supplied."""


class DuplicateJobError(ValueError):
    """Raised when a job id is added twice while still queued."""


class JobQueue:
    """Job queue ordered by priority, FIFO within equal priority.

    - 0 -> Normal (default)
    - 1 -> High
    - 2 -> Critical
    """

    __slots__ = ("_heap", "_seq", "_jobs")

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, JobId, Payload]] = []
        self._seq = itertools.count()
        self._jobs: Dict[JobId, Payload] = {}

    # ---------------------------------------------------------------- add
    def add_job(self, job_id: str, payload: Payload, priority: int = 0) -> JobId:
        """Enqueue `job_id` with `payload` at the given priority level."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        priority = self._validate_priority(priority)

        if job_id in self._jobs:
            raise DuplicateJobError(f"job already queued: {job_id!r}")

        self._jobs[job_id] = payload
        heapq.heappush(self._heap, (-priority, next(self._seq), job_id, payload))
        return job_id

    @staticmethod
    def _validate_priority(priority: int) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority not in PRIORITY_LEVELS:
            raise InvalidPriorityError(
                f"priority must be one of {PRIORITY_LEVELS}, got {priority!r}"
            )
        return priority

    # --------------------------------------------------------------- fetch
    def get_next_job(self) -> Tuple[JobId, Payload] | None:
        """Remove and return the highest-priority job as (job_id, payload).

        Ties are broken FIFO. Returns None when the queue is empty.
        """
        while self._heap:
            _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
            if job_id not in self._jobs:      # stale entry (cancelled/re-added)
                continue
            del self._jobs[job_id]
            return job_id, payload
        return None

    def peek_next_job(self) -> Tuple[JobId, Payload] | None:
        """Return the next job without removing it from the queue."""
        while self._heap:
            _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
            if job_id not in self._jobs:
                continue
            heapq.heappush(self._heap, (_neg_priority, _seq, job_id, payload))
            return job_id, payload
        return None

    # ------------------------------------------------------- queue helpers
    def cancel_job(self, job_id: str) -> bool:
        """Drop a queued job; returns True if it was present."""
        if job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        return True

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    def priority_of(self, job_id: str) -> int:
        for _neg_priority, _seq, jid, _payload in self._heap:
            if jid == job_id and job_id in self._jobs:
                return -_neg_priority
        raise KeyError(job_id)

    def is_empty(self) -> bool:
        return not self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()

    # ------------------------------------------------------------ running
    def run_next(self, handler: Callable[[Payload], Any]) -> Tuple[JobId, Any] | None:
        """Pop the next job, pass its payload to `handler`, return (job_id, result)."""
        job = self.get_next_job()
        if job is None:
            return None
        job_id, payload = job
        return job_id, handler(payload)

    def drain(self, handler: Callable[[Payload], Any]) -> list[tuple[JobId, Any]]:
        """Run every queued job in priority order; returns (job_id, result) pairs."""
        results: list[tuple[JobId, Any]] = []
        while True:
            job = self.get_next_job()
            if job is None:
                return results
            job_id, payload = job
            results.append((job_id, handler(payload)))

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"