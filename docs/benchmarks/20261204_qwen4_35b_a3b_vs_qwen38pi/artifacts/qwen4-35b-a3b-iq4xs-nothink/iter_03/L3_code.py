from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    """Priority-based job scheduling queue.

    Higher priority jobs are processed before lower priority jobs.
    Jobs with the same priority maintain FIFO order.
    """

    def __init__(self) -> None:
        # Each entry is a tuple: (priority, sequence_number, job_id, job_data)
        # The counter guarantees stable FIFO ordering for equal priorities.
        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, job_data: dict[str, Any], priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (default=0)."""
        self._queue.append((priority, next(self._counter), job_id, job_data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return the highest priority job as (job_id, job_data), or None if empty.

        The job is removed from the queue. Ties are broken by insertion order.
        """
        if not self._queue:
            return None

        # Find the entry with the highest priority; counter ensures FIFO for ties.
        best_index = 0
        best_priority = self._queue[0][0]
        for i in range(1, len(self._queue)):
            if self._queue[i][0] > best_priority:
                best_priority = self._queue[i][0]
                best_index = i

        _, _, job_id, job_data = self._queue.pop(best_index)
        return job_id, job_data

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # critical
    print(queue.get_next_job())  # high
    print(queue.get_next_job())  # normal
    print(queue.get_next_job())  # None