"""Priority-based job scheduling queue."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Iterator
from typing import Any

# Public type alias: a job is its name plus its payload.
Job = tuple[str, dict]

# Priority levels
NORMAL = 0
HIGH = 1
CRITICAL = 2

PRIORITY_NAMES: dict[int, str] = {
    NORMAL: "normal",
    HIGH: "high",
    CRITICAL: "critical",
}


class JobQueue:
    """Queue where higher priority jobs are processed first.

    Jobs sharing the same priority are served in FIFO (insertion) order.
    """

    __slots__ = ("_heap", "_counter", "_default_priority")

    def __init__(self, default_priority: int = NORMAL) -> None:
        # Heap entries: (-priority, sequence, id, name, payload)
        self._heap: list[tuple[int, int, int, str, dict]] = []
        self._counter = itertools.count()
        self._default_priority = self._validate_priority(default_priority)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(
                f"priority must be an int (0=normal, 1=high, 2=critical), got {priority!r}"
            )
        return int(priority)

    @staticmethod
    def _validate_name(name: Any) -> str:
        if not isinstance(name, str):
            raise TypeError(f"job name must be a str, got {name!r}")
        return name

    @staticmethod
    def _validate_payload(payload: Any) -> dict:
        if payload is None:
            return {}
        if not isinstance(payload, dict):
            raise TypeError(f"job payload must be a dict, got {type(payload).__name__}")
        return payload

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def add_job(self, name: str, payload: dict | None = None, priority: int = 0) -> None:
        """Add a job to the queue.

        Args:
            name: Job identifier.
            payload: Arbitrary dict of job data (defaults to an empty dict).
            priority: 0 = normal (default), 1 = high, 2 = critical.
                      Higher values are scheduled before lower ones.
        """
        name = self._validate_name(name)
        payload = self._validate_payload(payload)
        priority = self._validate_priority(priority)

        sequence = next(self._counter)
        entry = (-priority, sequence, 0, name, payload)
        heapq.heappush(self._heap, entry)

    def get_next_job(self) -> Job | None:
        """Remove and return the highest priority job as (name, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None
        _neg_priority, _sequence, _job_id, name, payload = heapq.heappop(self._heap)
        return (name, payload)

    def peek_next_job(self) -> Job | None:
        """Return the next job without removing it (None if empty)."""
        if not self._heap:
            return None
        _neg_priority, _sequence, _job_id, name, payload = self._heap[0]
        return (name, payload)

    def peek_priority(self) -> int | None:
        """Priority of the next job to run, or None if empty."""
        if not self._heap:
            return None
        return -self._heap[0][0]

    def process_next(self, handler: Callable[[str, dict], Any]) -> Any:
        """Pop the next job, pass it to ``handler`` and return the result."""
        job = self.get_next_job()
        if job is None:
            return None
        name, payload = job
        return handler(name, payload)

    def drain(self, handler: Callable[[str, dict], Any]) -> list[Any]:
        """Process every job in priority order; returns handler results."""
        results = []
        while self._heap:
            job = self.get_next_job()
            if job is None:
                break
            results.append(handler(job[0], job[1]))
        return results

    def jobs(self) -> list[Job]:
        """All jobs ordered by scheduling precedence (copy)."""
        return [(name, payload) for _n, _s, _i, name, payload in sorted(self._heap)]

    def clear(self) -> None:
        """Drop every job."""
        self._heap.clear()

    def requeue(self, job: Job, priority: int | None = None) -> None:
        """Re-insert a previously returned job (optionally with a new priority)."""
        if not isinstance(job, tuple) or len(job) != 2:
            raise TypeError("job must be a (name, payload) tuple")
        name, payload = job
        prio = self.peek_priority() if priority is None else priority
        if priority is None:
            # keep the job's original slot: use the largest existing priority bucket
            prio = max((-e[0] for e in self._heap), default=self._default_priority)
        self.add_job(name, payload, priority=prio)

    # ------------------------------------------------------------------
    # dunders
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[Job]:
        return iter(self.jobs())

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, tuple) and len(item) == 2:
            return item in self.jobs()
        return any(name == item for _n, _s, _i, name, _p in self._heap)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        counts: dict[int, int] = {}
        for neg_p, *_rest in self._heap:
            counts[-neg_p] = counts.get(-neg_p, 0) + 1
        breakdown = ", ".join(
            f"{PRIORITY_NAMES.get(p, p)}={c}" for p, c in sorted(counts, reverse=True)
        )
        return f"JobQueue(size={len(self._heap)}{'; ' + breakdown if breakdown else ''})"