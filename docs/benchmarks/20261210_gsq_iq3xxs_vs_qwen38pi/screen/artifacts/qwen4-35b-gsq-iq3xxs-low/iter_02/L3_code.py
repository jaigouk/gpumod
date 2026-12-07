import heapq
import itertools
from typing import Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 - Normal (default)
        1 - High
        2 - Critical

    Jobs are ordered by descending priority; ties are broken by
    insertion order (FIFO).
    """

    def __init__(self):
        self._heap = []          # (-priority, seq, job_id, payload)
        self._counter = itertools.count()
        self._jobs = {}          # job_id -> payload (queued jobs only)

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Add a job to the queue with the given priority."""
        if priority not in (0, 1, 2):
            raise ValueError(
                f"Invalid priority {priority!r}; must be one of 0, 1, 2"
            )
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job id: {job_id!r}")

        entry = (-priority, next(self._counter), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._jobs[job_id] = payload

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return (job_id, payload) of the highest priority job,
        or None if the queue is empty."""
        if not self._heap:
            return None

        _, _, job_id, payload = heapq.heappop(self._heap)
        self._jobs.pop(job_id, None)
        return job_id, payload

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        """Cancel a queued job. Returns True if it was removed."""
        if job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        self._heap = [e for e in self._heap if e[2] != job_id]
        heapq.heapify(self._heap)
        return True

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()