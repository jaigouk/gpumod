from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first:
        0 -> Normal (default)
        1 -> High
        2 -> Critical
    Jobs with equal priority are served in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()  # guarantees FIFO within a priority
        self._jobs: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_priority(priority: int) -> int:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an integer")
        if not 0 <= priority <= 2:
            raise ValueError(
                "priority must be 0 (Normal), 1 (High) or 2 (Critical)"
            )
        return priority

    def _push(self, job_id: str, payload: dict[str, Any], priority: int) -> None:
        seq = next(self._counter)
        # max-heap on priority (negated), FIFO on insertion order
        heapq.heappush(self._heap, (-priority, seq, job_id, payload))
        self._jobs[job_id] = payload

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any] | None = None,
        priority: int = 0,
    ) -> None:
        """Add a job with an optional priority (default 0 = Normal)."""
        self._validate_priority(priority)
        if job_id in self._jobs:
            raise ValueError(f"duplicate job id: {job_id!r}")
        self._push(job_id, payload if payload is not None else {}, priority)

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority job (FIFO within a priority).

        Returns None when the queue is empty.
        """
        while self._heap:
            _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
            if job_id in self._jobs:          # skip cancelled / removed jobs
                self._jobs.pop(job_id, None)
                return job_id, payload
        return None

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        for _neg_priority, _seq, job_id, payload in sorted(
            self._heap, key=lambda item: (-item[0], item[1])
        ):
            if job_id in self._jobs:
                return job_id, payload
        return None

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. True if it was found and removed."""
        if job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        return True

    def priority_of(self, job_id: str) -> int | None:
        for _neg_priority, _seq, jid, _payload in self._heap:
            if jid == job_id and job_id in self._jobs:
                return -_neg_priority
        return None

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)