from __future__ import annotations

import heapq
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator

PRIORITY_NORMAL: int = 0
PRIORITY_HIGH: int = 1
PRIORITY_CRITICAL: int = 2


@dataclass(slots=True)
class Job:
    name: str
    payload: dict[str, Any]
    priority: int = PRIORITY_NORMAL
    sequence: int = 0


class JobQueue:
    """Priority queue of jobs.

    Higher priority jobs are dequeued first; jobs of equal priority keep FIFO order.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, Job]] = []
        self._sequence: int = 0
        self._lock = threading.RLock()

    # --- producer side -------------------------------------------------
    def add_job(self, name: str, payload: dict[str, Any], priority: int = PRIORITY_NORMAL) -> None:
        if not isinstance(name, str):
            raise TypeError(f"job name must be str, got {type(name).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be dict, got {type(payload).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be int, got {type(priority).__name__}")

        with self._lock:
            job = Job(name, payload, priority, self._sequence)
            self._sequence += 1
            # Negate priority so heapq (min-heap) yields the highest priority first;
            # the monotonic sequence number preserves FIFO order within a priority.
            heapq.heappush(self._heap, (-job.priority, job.sequence, job))

    # --- consumer side -------------------------------------------------
    def get_next_job(self) -> tuple[str, dict] | None:
        with self._lock:
            if not self._heap:
                return None
            _, _, job = heapq.heappop(self._heap)
            return job.name, job.payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        with self._lock:
            if not self._heap:
                return None
            _, _, job = self._heap[0]
            return job.name, job.payload

    def process_all(self, handler: Callable[[str, dict], Any]) -> list[Any]:
        results: list[Any] = []
        while (job := self.get_next_job()) is not None:
            name, payload = job
            results.append(handler(name, payload))
        return results

    # --- inspection ----------------------------------------------------
    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def __bool__(self) -> bool:
        return len(self) > 0

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def jobs(self) -> list[tuple[str, dict]]:
        """Jobs in dequeue order (highest priority / oldest first)."""
        with self._lock:
            return [(j.name, j.payload) for _, _, j in sorted(self._heap, key=lambda t: (t[0], t[1]))]

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        return iter(self.jobs())

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"