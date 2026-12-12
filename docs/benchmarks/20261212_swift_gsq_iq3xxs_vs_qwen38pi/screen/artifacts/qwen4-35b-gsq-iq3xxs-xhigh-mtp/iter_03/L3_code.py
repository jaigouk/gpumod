"""Priority-based job scheduling queue.

Priority levels:
    0 -> Normal   (default)
    1 -> High
    2 -> Critical
Higher priority values are always dispatched first; ties are resolved FIFO.
"""

from __future__ import annotations

import heapq
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

NORMAL: int = 0
HIGH: int = 1
CRITICAL: int = 2

PRIORITY_NAMES: Dict[int, str] = {
    0: "normal",
    1: "high",
    2: "critical",
}


class JobNotFoundError(KeyError):
    """Raised when a job id is not present in the queue."""


class JobQueue:
    """A queue that dispatches jobs by priority, FIFO within equal priority."""

    __slots__ = ("_heap", "_jobs", "_counter", "_max_priority")

    def __init__(
        self,
        jobs: Optional[List[Tuple[str, dict]]] = None,
        max_priority: Optional[int] = None,
    ) -> None:
        # heap entries are (-priority, sequence, job_id): the negated priority
        # makes higher priority pop first, sequence keeps FIFO stable.
        self._heap: List[Tuple[int, int, str]] = []
        self._jobs: Dict[str, dict] = {}
        self._counter: int = 0
        self._max_priority: Optional[int] = max_priority
        if jobs:
            for job_id, payload in jobs:
                self.add_job(job_id, payload)

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: dict | None = None,
        priority: int = 0,
    ) -> str:
        """Enqueue a job. Higher `priority` values run sooner; ties are FIFO."""
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if self._max_priority is not None and priority > self._max_priority:
            raise ValueError(
                f"priority {priority} exceeds allowed maximum {self._max_priority}"
            )
        if job_id in self._jobs:
            raise ValueError(f"duplicate job id: {job_id!r}")

        self._jobs[job_id] = dict(payload) if payload is not None else {}
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1
        return job_id

    def remove_job(self, job_id: str) -> dict:
        """Cancel/remove a job and return its payload (lazy heap deletion)."""
        try:
            return self._jobs.pop(job_id)
        except KeyError:
            raise JobNotFoundError(job_id) from None

    def get_job(self, job_id: str) -> dict:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFoundError(job_id) from None

    def get_priority(self, job_id: str) -> int:
        for neg_prio, _seq, jid in self._heap:
            if jid == job_id and jid in self._jobs:
                return -neg_prio
        raise JobNotFoundError(job_id)

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()
        self._counter = 0

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Tuple[str, dict] | None:
        """Return the next job without removing it."""
        while self._heap and self._heap[0][2] not in self._jobs:
            heapq.heappop(self._heap)  # drop cancelled entries
        if not self._heap:
            return None
        job_id = self._heap[0][2]
        return job_id, dict(self._jobs[job_id])

    def get_next_job(self) -> Tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload).

        Returns None when the queue is empty. Equal priorities keep FIFO order.
        """
        while self._heap and self._heap[0][2] not in self._jobs:
            heapq.heappop(self._heap)
        if not self._heap:
            return None
        _neg_prio, _seq, job_id = heapq.heappop(self._heap)
        return job_id, self._jobs.pop(job_id)

    # Alias used by some schedulers.
    pop_job = get_next_job

    def next_priority(self) -> int | None:
        """Priority of the job that would be dispatched next, if any."""
        peek = self.peek_next_job()
        if peek is None:
            return None
        return self.get_priority(peek[0])

    # ------------------------------------------------------------------ #
    # Bulk / helpers
    # ------------------------------------------------------------------ #
    def process(self, handler: Callable[[str, dict], Any]) -> List[Any]:
        """Dispatch every queued job (highest priority first) to `handler`."""
        results: List[Any] = []
        while True:
            job = self.get_next_job()
            if job is None:
                return results
            job_id, payload = job
            results.append(handler(job_id, payload))

    def scheduled_order(self) -> List[Tuple[str, dict]]:
        """Snapshot of jobs in the order they would be dispatched."""
        snapshot = JobQueue(max_priority=self._max_priority)
        snapshot._jobs = dict(self._jobs)
        snapshot._heap = list(self._heap)
        snapshot._counter = self._counter
        out: List[Tuple[str, dict]] = []
        while True:
            job = snapshot.get_next_job()
            if job is None:
                return out
            out.append(job)

    def __iter__(self) -> Iterator[Tuple[str, dict]]:
        return iter(self.scheduled_order())

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def is_empty(self) -> bool:
        return not self._jobs

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal-2"}, priority=0)
    queue.add_job("high-2", {"type": "high-2"}, priority=1)

    assert queue.peek_next_job() == ("critical", {"type": "critical"})

    while (job := queue.get_next_job()) is not None:
        print(job)