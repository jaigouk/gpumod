from __future__ import annotations

import heapq
import threading
from typing import Any, Callable, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = normal, 1 = high, 2 = critical.
    Higher priority is processed first; ties are resolved FIFO.
    """

    PRIORITIES: dict[int, str] = {0: "normal", 1: "high", 2: "critical"}

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq: int = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ API

    def add_job(
        self,
        name: str,
        data: Optional[dict[str, Any]] = None,
        priority: int = 0,
    ) -> str:
        """Enqueue a job. Returns the job name."""
        priority = self._validate_priority(priority)
        with self._lock:
            self._seq += 1
            heapq.heappush(
                self._heap, (-priority, self._seq, str(name), dict(data or {}))
            )
        return str(name)

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return (name, data) of the highest-priority job, or None."""
        with self._lock:
            if not self._heap:
                return None
            _, _, name, data = heapq.heappop(self._heap)
            return name, data

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it, or None."""
        with self._lock:
            if not self._heap:
                return None
            _, _, name, data = self._heap[0]
            return name, data

    def drain(self) -> list[tuple[str, dict[str, Any]]]:
        """Remove all jobs in scheduling order."""
        with self._lock:
            out = [heapq.heappop(self._heap) for _ in self._heap]
            self._heap.clear()
            return [(name, data) for _, _, name, data in out]

    def process(
        self, handler: Callable[[str, dict[str, Any]], Any], max_jobs: Optional[int] = None
    ) -> int:
        """Process queued jobs (highest priority first) until empty."""
        count = 0
        while max_jobs is None or count < max_jobs:
            job = self.get_next_job()
            if job is None:
                break
            handler(*job)
            count += 1
        return count

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._seq = 0

    # ------------------------------------------------------------- dunder

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _validate_priority(priority: int) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority not in JobQueue.PRIORITIES:
            raise ValueError(
                f"priority must be one of {sorted(JobQueue.PRIORITIES)}"
            )
        return priority


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    results = []
    queue.process(lambda name, data: results.append(name))
    print(results)  # ['critical', 'high', 'normal', 'normal-2']