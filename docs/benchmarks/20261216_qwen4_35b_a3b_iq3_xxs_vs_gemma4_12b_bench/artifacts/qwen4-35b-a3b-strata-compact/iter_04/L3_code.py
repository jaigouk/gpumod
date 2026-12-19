from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass(order=False)
class Job:
    job_id: str
    data: dict
    priority: int = 0
    sequence: int = 0


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first (0=Normal, 1=High, 2=Critical).
    Jobs with equal priority are processed in FIFO order.
    """

    def __init__(self):
        self._queue = deque()
        self._sequence = 0
        self._completed = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job with an optional priority (default 0)."""
        if priority < 0:
            raise ValueError("priority must be non-negative")
        self._sequence += 1
        job = Job(job_id=job_id, data=dict(data), priority=priority, sequence=self._sequence)
        self._queue.append(job)
        self._queue = self._reorder(self._queue)

    def _reorder(self, queue: deque) -> deque:
        # Stable sort: highest priority first, ties keep insertion order.
        return deque(sorted(queue, key=lambda j: (-j.priority, j.sequence)))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, data)."""
        if not self._queue:
            return None
        job = self._queue.popleft()
        self._completed += 1
        return job.job_id, dict(job.data)

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._queue:
            return None
        job = self._queue[0]
        return job.job_id, dict(job.data)

    def size(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0

    def drain(self) -> list[tuple[str, dict]]:
        """Return all jobs in processing order without removing them."""
        return [(job.job_id, dict(job.data)) for job in self._queue]

    def clear(self) -> None:
        self._queue.clear()

    def __len__(self) -> int:
        return len(self._queue)