from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Callable, Iterable, Iterator, Optional

NORMAL = 0
HIGH = 1
CRITICAL = 2

PRIORITY_LEVELS = {NORMAL: "Normal", HIGH: "High", CRITICAL: "Critical"}


class Job:
    """A single scheduled job."""

    __slots__ = ("name", "payload", "priority", "sequence")

    def __init__(self, name: str, payload: dict, priority: int, sequence: int) -> None:
        self.name = name
        self.payload = payload
        self.priority = priority
        self.sequence = sequence

    def as_tuple(self) -> tuple[str, dict]:
        return self.name, self.payload

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Job(name={self.name!r}, payload={self.payload!r}, "
            f"priority={self.priority}, sequence={self.sequence})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Job):
            return NotImplemented
        return (
            self.name == other.name
            and self.payload == other.payload
            and self.priority == other.priority
        )


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first; equal priorities keep FIFO order.
    Priority levels: 0 = Normal (default), 1 = High, 2 = Critical.
    """

    def __init__(self, jobs: Optional[Iterable[tuple[str, dict, int]]] = None) -> None:
        # Heap entries: (-priority, sequence, job)
        # sequence guarantees FIFO ordering for equal priorities and prevents
        # the heap from ever comparing dicts.
        self._heap: list[tuple[int, int, Job]] = []
        self._counter = itertools.count()
        self._lock = threading.RLock()
        if jobs:
            for name, payload, priority in jobs:
                self.add_job(name, payload, priority)

    # ------------------------------------------------------------------ #
    # Enqueue
    # ------------------------------------------------------------------ #
    def add_job(self, name: str, payload: dict, priority: int = NORMAL) -> Job:
        """Add a job. Higher `priority` runs sooner; ties are FIFO."""
        if not isinstance(name, str):
            raise TypeError("job name must be a string")
        if not isinstance(payload, dict):
            raise TypeError("job payload must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")

        sequence = next(self._counter)
        job = Job(name, payload, priority, sequence)
        with self._lock:
            heapq.heappush(self._heap, (-priority, sequence, job))
        return job

    # Convenience helpers -------------------------------------------------
    def add_normal(self, name: str, payload: dict) -> Job:
        return self.add_job(name, payload, priority=NORMAL)

    def add_high(self, name: str, payload: dict) -> Job:
        return self.add_job(name, payload, priority=HIGH)

    def add_critical(self, name: str, payload: dict) -> Job:
        return self.add_job(name, payload, priority=CRITICAL)

    # ------------------------------------------------------------------ #
    # Dequeue
    # ------------------------------------------------------------------ #
    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job as (name, payload)."""
        job = self.pop_job()
        return job.as_tuple() if job is not None else None

    def pop_job(self) -> Job | None:
        """Remove and return the highest-priority Job object."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job = heapq.heappop(self._heap)
            return job

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest-priority job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            return self._heap[0][2].as_tuple()

    def peek_job(self) -> Job | None:
        with self._lock:
            return self._heap[0][2] if self._heap else None

    def process_next(self, handler: Callable[[str, dict], Any]) -> Any:
        """Pop the next job and pass it to `handler(name, payload)`."""
        job = self.pop_job()
        if job is None:
            return None
        return handler(job.name, job.payload)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        return len(self) > 0

    def is_empty(self) -> bool:
        return len(self) == 0

    def priority_counts(self) -> dict[int, int]:
        counts = {NORMAL: 0, HIGH: 0, CRITICAL: 0}
        with self._lock:
            for neg_priority, _, _ in self._heap:
                priority = -neg_priority
                counts[priority] = counts.get(priority, 0) + 1
        return counts

    def jobs(self) -> list[Job]:
        """Snapshot of pending jobs in processing order (not consumed)."""
        with self._lock:
            return [job for _, _, job in sorted(self._heap)]

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._counter = itertools.count()

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        return iter(self.jobs())

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(size={len(self)}, counts={self.priority_counts()})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal_2", {"type": "normal"})

    order = []
    while (nxt := queue.get_next_job()) is not None:
        order.append(nxt)
    print(order)