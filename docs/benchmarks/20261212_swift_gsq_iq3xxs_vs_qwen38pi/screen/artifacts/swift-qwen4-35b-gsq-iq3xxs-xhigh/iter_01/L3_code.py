"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal   (default)
    1 -> High
    2 -> Critical
Higher numeric priority is processed first; ties are broken FIFO.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Iterator, Tuple

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

Job = Tuple[str, dict]


class JobQueue:
    """FIFO queue with priority support.

    Entries are stored in a heap keyed by (-priority, insertion_sequence),
    so the highest priority job is always at the top and equal-priority
    jobs come out in the order they were added.
    """

    __slots__ = ("_heap", "_counter", "_added", "_popped")

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._added = 0
        self._popped = 0

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        """Enqueue `job_id` with `payload` at `priority` (0 = normal)."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")

        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        self._added += 1

    def get_next_job(self) -> Job | None:
        """Pop and return the highest-priority job as (job_id, payload), or None."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._popped += 1
        return job_id, payload

    # ------------------------------------------------------------- helpers

    def peek(self) -> Job | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()

    def drain(self) -> Iterator[Job]:
        """Yield all jobs in processing order and empty the queue."""
        while self._heap:
            yield self.get_next_job()  # type: ignore[misc]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        top = self.peek()
        return (
            f"<JobQueue len={len(self)} "
            f"next={top[0] if top else None} "
            f"added={self._added} popped={self._popped}>"
        )


def _demo() -> None:  # pragma: no cover - demo only
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    order = [queue.get_next_job() for _ in range(len(queue))]
    assert order == [("critical", {"type": "critical"}),
                     ("high", {"type": "high"}),
                     ("normal", {"type": "normal"})]
    assert queue.get_next_job() is None