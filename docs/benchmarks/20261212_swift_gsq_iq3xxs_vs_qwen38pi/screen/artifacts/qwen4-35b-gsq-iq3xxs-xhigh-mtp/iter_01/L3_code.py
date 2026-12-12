"""Priority-based job scheduling.

Priority levels:
    0 -> Normal    (default)
    1 -> High
    2 -> Critical

Ordering rules:
    1. Higher priority is scheduled before lower priority.
    2. Equal priorities preserve FIFO (insertion) order.
"""

from __future__ import annotations

import heapq
from itertools import count
from typing import Callable, Dict, Iterator, List, Optional, Tuple

Job = Tuple[str, Dict]

PRIORITY_NORMAL: int = 0
PRIORITY_HIGH: int = 1
PRIORITY_CRITICAL: int = 2

_PRIORITY_NAMES: Dict[int, str] = {
    PRIORITY_NORMAL: "normal",
    PRIORITY_HIGH: "high",
    PRIORITY_CRITICAL: "critical",
}


class JobQueue:
    """Queue of jobs ordered by priority, FIFO within a priority level."""

    __slots__ = ("_heap", "_counter", "_completed", "_failed", "default_priority")

    def __init__(self, default_priority: int = PRIORITY_NORMAL) -> None:
        if not isinstance(default_priority, int) or isinstance(default_priority, bool):
            raise TypeError("default_priority must be an int")
        self._heap: List[Tuple[int, int, str, Dict]] = []
        self._counter = count()
        self._completed: List[Job] = []
        self._failed: List[Tuple[Job, BaseException]] = []
        self.default_priority = default_priority

    # ------------------------------------------------------------------ add

    def add_job(
        self,
        job_id: str,
        payload: Optional[Dict] = None,
        priority: int = PRIORITY_NORMAL,
    ) -> str:
        """Enqueue `job_id` with `payload` at `priority` (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        data: Dict = {} if payload is None else dict(payload)
        # (-priority, sequence) guarantees: higher priority first, FIFO on ties.
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))
        return job_id

    # ------------------------------------------------------------------ read

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest priority job as (job_id, payload)."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> Optional[Job]:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, dict(payload)

    def jobs(self) -> List[Job]:
        """All jobs in scheduled order (highest priority first)."""
        return [(job_id, dict(payload)) for _, _, job_id, payload in sorted(self._heap)]

    def priority_of(self, job_id: str) -> Optional[int]:
        """Priority of an enqueued job, or None if not present."""
        for neg_pri, _, jid, _ in self._heap:
            if jid == job_id:
                return -neg_pri
        return None

    @staticmethod
    def priority_name(priority: int) -> str:
        return _PRIORITY_NAMES.get(priority, f"unknown({priority})")

    # --------------------------------------------------------------- mutate

    def remove_job(self, job_id: str) -> bool:
        """Remove a pending job by id; True if it was present."""
        for entry in self._heap:
            if entry[2] == job_id:
                self._heap.remove(entry)
                heapq.heapify(self._heap)
                return True
        return False

    def clear(self) -> int:
        """Drop all pending jobs, returning how many were discarded."""
        n = len(self._heap)
        self._heap.clear()
        return n

    # ------------------------------------------------------------- execute

    def run_next(self, handler: Callable[[str, Dict], object]) -> Optional[Job]:
        """Pop the next job, pass it to `handler`, and record the outcome."""
        job = self.get_next_job()
        if job is None:
            return None
        try:
            handler(job[0], job[1])
        except BaseException as exc:  # keep the queue usable either way
            self._failed.append((job, exc))
        else:
            self._completed.append(job)
        return job

    def run_all(self, handler: Callable[[str, Dict], object]) -> List[Job]:
        """Process every pending job in priority order."""
        done: List[Job] = []
        while (job := self.get_next_job()) is not None:
            done.append(job)
            self._completed.append(job)
            handler(job[0], job[1])
        return done

    # -------------------------------------------------------------- history

    @property
    def completed(self) -> List[Job]:
        return list(self._completed)

    @property
    def failed(self) -> List[Tuple[Job, BaseException]]:
        return list(self._failed)

    # ----------------------------------------------------------- protocol

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __contains__(self, job_id: object) -> bool:
        return any(entry[2] == job_id for entry in self._heap)

    def __iter__(self) -> Iterator[Job]:
        return iter(self.jobs())

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self._heap)} default_priority={self.default_priority}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})

    while (job := queue.get_next_job()) is not None:
        print(job)