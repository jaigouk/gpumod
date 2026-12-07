from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

_PRIORITY_NAMES: Dict[int, str] = {
    PRIORITY_NORMAL: "Normal",
    PRIORITY_HIGH: "High",
    PRIORITY_CRITICAL: "Critical",
}

Job = Tuple[str, Dict[str, Any]]


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first; ties are broken FIFO.
    Priorities: 0 = Normal (default), 1 = High, 2 = Critical.
    """

    __slots__ = ("_heap", "_counter", "_handlers", "_size", "_max_priority")

    def __init__(self, default_priority: int = PRIORITY_NORMAL) -> None:
        self._heap: list[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()          # monotonic tie-breaker -> FIFO
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
        self._size = 0
        self._max_priority = default_priority

    # ------------------------------------------------------------------ #
    # Enqueue
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = PRIORITY_NORMAL,
    ) -> Job:
        """Add a job. Higher `priority` runs first; equal priority is FIFO."""
        if not isinstance(name, str):
            raise TypeError("job name must be a string")
        if payload is not None and not isinstance(payload, dict):
            raise TypeError("job payload must be a dict or None")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")

        data: Dict[str, Any] = dict(payload or {})
        data.setdefault("priority", priority)
        entry = (-priority, next(self._counter), name, data)   # negate: min-heap = max-priority
        heapq.heappush(self._heap, entry)
        self._size += 1
        if priority > self._max_priority:
            self._max_priority = priority
        return (name, data)

    # Convenience wrappers -------------------------------------------------
    def add_normal(self, name: str, payload: Optional[Dict[str, Any]] = None) -> Job:
        return self.add_job(name, payload, priority=PRIORITY_NORMAL)

    def add_high(self, name: str, payload: Optional[Dict[str, Any]] = None) -> Job:
        return self.add_job(name, payload, priority=PRIORITY_HIGH)

    def add_critical(self, name: str, payload: Optional[Dict[str, Any]] = None) -> Job:
        return self.add_job(name, payload, priority=PRIORITY_CRITICAL)

    def add_many(self, jobs: Iterable[Tuple[str, Dict[str, Any]]], priority: int = PRIORITY_NORMAL) -> None:
        for name, payload in jobs:
            self.add_job(name, payload, priority=priority)

    # ------------------------------------------------------------------ #
    # Dequeue
    # ------------------------------------------------------------------ #
    def get_next_job(self) -> Optional[Job]:
        """Return (name, payload) of the highest-priority job, or None if empty.

        Pops the job from the queue.
        """
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        self._size -= 1
        return (name, data)

    def peek_next_job(self) -> Optional[Job]:
        """Return (name, payload) of the next job without removing it."""
        if not self._heap:
            return None
        _, _, name, data = self._heap[0]
        return (name, data)

    def remove_job(self, name: str) -> Optional[Job]:
        """Remove and return the first enqueued job with the given name."""
        for i, (_, _, job_name, data) in enumerate(self._heap):
            if job_name == name:
                entry = self._heap.pop(i)
                heapq.heapify(self._heap)
                self._size -= 1
                return (entry[2], entry[3])
        return None

    # ------------------------------------------------------------------ #
    # Handlers / execution
    # ------------------------------------------------------------------ #
    def register_handler(self, name: str, handler: Callable[[Dict[str, Any]], Any]) -> None:
        self._handlers[name] = handler

    def process_next(self) -> Any:
        """Pop the next job and run its registered handler, if any."""
        job = self.get_next_job()
        if job is None:
            return None
        name, data = job
        handler = self._handlers.get(name)
        return handler(data) if handler else data

    def process_all(self) -> list:
        results = []
        while True:
            job = self.get_next_job()
            if job is None:
                break
            name, data = job
            handler = self._handlers.get(name)
            results.append(handler(data) if handler else data)
        return results

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def size(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def priority_name(self, priority: int) -> str:
        return _PRIORITY_NAMES.get(priority, f"Unknown({priority})")

    def drain(self) -> list[Job]:
        """Return all jobs in processing order and empty the queue."""
        jobs = [self.get_next_job() for _ in range(self._size)]
        self._size = 0
        return [j for j in jobs if j is not None]

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __iter__(self):
        snapshot = sorted(self._heap)
        for _, _, name, data in snapshot:
            yield (name, data)

    def __repr__(self) -> str:
        order = ", ".join(f"{n}(p={-p})" for p, _, n, _ in sorted(self._heap))
        return f"JobQueue(size={self._size}[{order}])"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal_2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)