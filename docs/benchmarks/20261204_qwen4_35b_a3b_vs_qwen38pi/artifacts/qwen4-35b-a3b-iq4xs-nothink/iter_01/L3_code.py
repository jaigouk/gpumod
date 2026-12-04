from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    """A priority-based job scheduling queue.

    Jobs are ordered by descending priority.  Among jobs that share the
    same priority, insertion order (FIFO) is preserved.
    """

    def __init__(self) -> None:
        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter: itertools.count[int] = itertools.count()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any],
        priority: int = 0,
    ) -> None:
        """Add a job to the queue with an optional *priority*.

        Higher priority values are processed first.  When priorities are
        equal the job added earlier is processed first (FIFO).
        """
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")

        # Negative of priority so that higher priority sorts first.
        # The monotonic counter guarantees FIFO within the same priority.
        entry = (-priority, next(self._counter), job_id, payload)
        self._queue.append(entry)
        self._queue.sort(key=lambda e: (e[0], e[1]))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority job as *(job_id, payload)*.

        Returns ``None`` when the queue is empty.
        """
        if not self._queue:
            return None

        _, _, job_id, payload = self._queue.pop(0)
        return (job_id, payload)

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the highest-priority job **without** removing it."""
        if not self._queue:
            return None

        _, _, job_id, payload = self._queue[0]
        return (job_id, payload)

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by *job_id*.  Returns True if found."""
        for idx, (_, _, jid, _) in enumerate(self._queue):
            if jid == job_id:
                self._queue.pop(idx)
                return True
        return False

    def __len__(self) -> int:
        return len(self._queue)

    def __bool__(self) -> bool:
        return bool(self._queue)

    def clear(self) -> None:
        """Remove all jobs from the queue."""
        self._queue.clear()

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"


# ------------------------------------------------------------------ #
# Quick demonstration / smoke-test                                     #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    queue = JobQueue()

    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    # Expected order: critical (2), high (1), normal (0), normal2 (0)
    while True:
        job = queue.get_next_job()
        if job is None:
            break
        print(job)