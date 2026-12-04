from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    """A priority-based job queue.

    Jobs are ordered by descending priority; ties are broken by insertion
    order (FIFO). Higher priority values mean the job is more urgent:
        0 -> Normal (default)
        1 -> High
        2 -> Critical
    """

    def __init__(self) -> None:
        # _counter guarantees a stable FIFO tie-break for equal priorities,
        # even when many jobs are enqueued in rapid succession.
        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, job_data: dict[str, Any], priority: int = 0) -> None:
        """Enqueue a job with an optional priority (default=0)."""
        # Tuple layout: (-priority, insertion_order, job_id, job_data)
        # Negating priority makes the highest priority sort first.
        self._queue.append((-priority, next(self._counter), job_id, job_data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the (job_id, job_data) of the most urgent job.

        Returns None if the queue is empty.
        """
        if not self._queue:
            return None

        # Find the entry with the smallest (-priority, insertion_order).
        best_index = min(range(len(self._queue)), key=lambda i: self._queue[i][:2])
        _, _, job_id, job_data = self._queue.pop(best_index)
        return job_id, job_data

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return not self._queue


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    while (job := queue.get_next_job()) is not None:
        print(job)
    # Expected order: critical -> high -> normal