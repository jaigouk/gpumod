from __future__ import annotations

import heapq
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

# Priority levels
PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2
MAX_PRIORITY = PRIORITY_CRITICAL
MIN_PRIORITY = 0

VALID_PRIORITIES: Tuple[int, ...] = (
    PRIORITY_NORMAL,
    PRIORITY_HIGH,
    PRIORITY_CRITICAL,
)


@dataclass(order=True)
class _Job:
    sort_key: Tuple[int, int]
    name: str
    payload: Dict[str, Any] = field(compare=False)
    priority: int = field(compare=False)
    sequence: int = field(compare=False)


class JobQueue:
    """Priority-based job queue.

    Higher priority jobs are dequeued first; ties are broken FIFO.
    """

    def __init__(self, jobs: Optional[Iterable[Tuple[str, Dict[str, Any], int]]] = None) -> None:
        self._heap: List[_Job] = []
        self._counter: int = 0
        self._lock = threading.RLock()
        if jobs:
            for name, payload, priority in jobs:
                self.add_job(name, payload, priority=priority)

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = PRIORITY_NORMAL,
    ) -> str:
        """Add a job. Higher `priority` runs sooner; equal priority keeps FIFO."""
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < MIN_PRIORITY:
            raise ValueError(f"priority must be >= {MIN_PRIORITY}, got {priority}")
        if priority > MAX_PRIORITY:
            raise ValueError(
                f"priority must be <= {MAX_PRIORITY} "
                f"(0=normal, 1=high, 2=critical), got {priority}"
            )

        job = _Job(
            sort_key=(-priority, self._counter),
            name=name,
            payload=dict(payload or {}),
            priority=priority,
            sequence=self._counter,
        )

        with self._lock:
            self._counter += 1
            heapq.heappush(self._heap, job)

        return name

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Remove and return the highest-priority job, or None if empty."""
        with self._lock:
            if not self._heap:
                return None
            job = heapq.heappop(self._heap)
            return job.name, job.payload

    # Convenience alias
    pop = get_next_job

    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            job = self._heap[0]
            return job.name, job.payload

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def process(self, handler: Callable[[str, Dict[str, Any]], Any]) -> List[Any]:
        """Drain the queue, applying `handler(name, payload)` to each job."""
        results: List[Any] = []
        while True:
            next_job = self.get_next_job()
            if next_job is None:
                break
            name, payload = next_job
            results.append(handler(name, payload))
        return results

    def remove_job(self, name: str, priority: Optional[int] = None) -> bool:
        """Remove the first matching job (by name, optionally by priority)."""
        with self._lock:
            for index, job in enumerate(self._heap):
                if job.name == name and (priority is None or job.priority == priority):
                    heapq.heappop(self._heap)
                    if index < len(self._heap):
                        # restore heap invariant after removing an arbitrary element
                        self._heap[index] = self._heap.pop()
                        heapq._siftup(self._heap, index)
                        heapq._siftdown(self._heap, 0, index)
                    return True
        return False

    def jobs(self) -> List[Tuple[str, Dict[str, Any], int]]:
        """Snapshot of queued jobs in processing order."""
        with self._lock:
            return [
                (job.name, dict(job.payload), job.priority)
                for job in sorted(self._heap)
            ]

    def jobs_by_priority(self) -> Dict[int, List[Tuple[str, Dict[str, Any]]]]:
        grouped: Dict[int, List[Tuple[str, Dict[str, Any]]]] = {
            level: [] for level in VALID_PRIORITIES
        }
        for job in sorted(self._heap):
            grouped.setdefault(job.priority, []).append((job.name, dict(job.payload)))
        return grouped

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def __iter__(self) -> Iterator[Tuple[str, Dict[str, Any]]]:
        while True:
            next_job = self.get_next_job()
            if next_job is None:
                return
            yield next_job

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(size={len(self)}, jobs={self.jobs()})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (item := queue.get_next_job()) is not None:
        print(item)
    # ('critical', {'type': 'critical'})
    # ('high', {'type': 'high'})
    # ('normal', {'type': 'normal'})
    # ('normal-2', {'type': 'normal'})