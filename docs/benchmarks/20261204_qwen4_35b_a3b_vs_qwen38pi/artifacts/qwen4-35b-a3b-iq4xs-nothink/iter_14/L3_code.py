from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    """Priority-based job scheduling queue.

    Jobs are processed in descending order of priority. When multiple jobs
    share the same priority, they are processed in FIFO (insertion) order.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical
    """

    def __init__(self) -> None:
        # Each entry is a tuple: (-priority, insertion_counter, job_id, payload)
        # Using -priority so higher priority sorts first with min-heap semantics.
        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, payload: dict[str, Any], *, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority level.

        Args:
            job_id: Unique identifier for the job.
            payload: Dictionary containing job data.
            priority: Priority level (0=Normal, 1=High, 2=Critical). Defaults to 0.
        """
        self._queue.append((-priority, next(self._counter), job_id, payload))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Retrieve and remove the highest-priority job from the queue.

        Returns:
            A tuple of (job_id, payload) for the next job to process,
            or None if the queue is empty.
        """
        if not self._queue:
            return None

        # Find the entry with the smallest -priority (i.e., highest priority),
        # breaking ties by smallest insertion counter (FIFO).
        best_idx = min(range(len(self._queue)), key=lambda i: (self._queue[i][0], self._queue[i][1]))
        _, _, job_id, payload = self._queue.pop(best_idx)
        return (job_id, payload)

    def __len__(self) -> int:
        return len(self._queue)

    def __bool__(self) -> bool:
        return len(self._queue) > 0

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """View the next job without removing it from the queue."""
        if not self._queue:
            return None
        best_idx = min(range(len(self._queue)), key=lambda i: (self._queue[i][0], self._queue[i][1]))
        _, _, job_id, payload = self._queue[best_idx]
        return (job_id, payload)

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by its ID. Returns True if found and removed."""
        for i, (_, _, jid, _) in enumerate(self._queue):
            if jid == job_id:
                self._queue.pop(i)
                return True
        return False

    def clear(self) -> None:
        """Remove all jobs from the queue."""
        self._queue.clear()


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    print(f"Queue length: {len(queue)}")

    while (job := queue.get_next_job()) is not None:
        job_id, payload = job
        print(f"Processing: {job_id} -> {payload}")