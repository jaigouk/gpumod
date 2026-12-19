from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Priority levels
# ---------------------------------------------------------------------------
NORMAL: int = 0
HIGH: int = 1
CRITICAL: int = 2

PRIORITY_NAMES: Dict[int, str] = {
    NORMAL: "normal",
    HIGH: "high",
    CRITICAL: "critical",
}

JobEntry = Tuple[int, int, str, Dict[str, Any]]  # (-priority, seq, name, payload)


class JobQueue:
    """
    Priority-based job queue.

    * Higher priority jobs are processed before lower priority jobs.
    * Jobs sharing the same priority are processed in FIFO order.
    """

    MIN_PRIORITY = NORMAL
    MAX_PRIORITY = CRITICAL

    def __init__(self, maxsize: Optional[int] = None) -> None:
        self._heap: List[JobEntry] = []
        self._counter: "itertools.count[int]" = itertools.count()
        self._maxsize: Optional[int] = maxsize

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------
    def add_job(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = NORMAL,
    ) -> str:
        """
        Enqueue a job.

        Args:
            name: unique-ish identifier for the job.
            payload: arbitrary job data (defaults to an empty dict).
            priority: 0 = Normal, 1 = High, 2 = Critical (default 0).

        Returns:
            The job name.
        """
        if not isinstance(name, str):
            raise TypeError(f"job name must be a str, got {type(name).__name__}")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict or None, got {type(payload).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < self.MIN_PRIORITY or priority > self.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between {self.MIN_PRIORITY} and "
                f"{self.MAX_PRIORITY} (got {priority})"
            )
        if self._maxsize is not None and len(self._heap) >= self._maxsize:
            raise RuntimeError("job queue is full")

        seq = next(self._counter)          # insertion counter -> FIFO tie-break
        entry: JobEntry = (-priority, seq, name, payload)
        heapq.heappush(self._heap, entry)
        return name

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        Remove and return the highest priority job as ``(name, payload)``.

        Jobs of equal priority are returned oldest-first (FIFO).
        Returns ``None`` when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, name, payload = heapq.heappop(self._heap)
        return name, payload

    def remove_job(self, name: str) -> bool:
        """Remove a job by name. Returns True if a job was removed."""
        for index, entry in enumerate(self._heap):
            if entry[2] == name:
                heapq.heappop(self._heap)          # drop the head
                self._heap.append(entry)           # re-add the candidate
                self._heap.pop(index)              # ...this is awkward; use rebuild
                heapq._heapify_max(self._heap) if False else None
                # Rebuild heap without the removed entry.
                heap = [e for e in self._heap if e is not entry]
                self._heap = heap
                heapq.heapify(self._heap)
                return True
        return False

    def clear(self) -> None:
        """Discard every queued job."""
        self._heap.clear()
        self._counter = itertools.count()

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the job that would be dequeued next, without removing it."""
        if not self._heap:
            return None
        _, _, name, payload = self._heap[0]
        return name, payload

    def priority_of(self, name: str) -> Optional[int]:
        """Return the priority of a queued job, or None if not queued."""
        for entry in self._heap:
            if entry[2] == name:
                return -entry[0]
        return None

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Iterate over jobs in scheduled execution order (non-destructive)."""
        return iter(
            [(entry[2], entry[3]) for entry in sorted(self._heap)]
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"<JobQueue size={len(self._heap)} order="
            f"{[(n, -p) for p, _, n, _ in sorted(self._heap)]}>"
        )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)  # FIFO after "normal"

    print("queued:", list(queue))
    print("peek:", queue.peek_next_job())

    while (job := queue.get_next_job()) is not None:
        print("processing:", job)