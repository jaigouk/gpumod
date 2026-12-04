from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    """Priority-based job scheduling queue.

    Jobs are processed by descending priority; ties are broken FIFO.
    """

    def __init__(self) -> None:
        self._jobs: list[tuple[int, int, str, dict[str, Any]]] = []
        # Each entry: (-priority, sequence, job_id, metadata)
        # Negated priority so smaller sorts first; sequence preserves FIFO.
        self._counter = itertools.count()

    def add_job(self, job_id: str, metadata: dict[str, Any], *, priority: int = 0) -> None:
        """Add a job with an optional priority (higher number = more urgent)."""
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        seq = next(self._counter)
        self._jobs.append((-priority, seq, job_id, metadata))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return (job_id, metadata) of the highest-priority job, or None if empty."""
        if not self._jobs:
            return None
        # Find the smallest (-priority, seq) entry — that's the highest priority / oldest.
        best_idx = min(range(len(self._jobs)), key=lambda i: (self._jobs[i][0], self._jobs[i][1]))
        _, _, job_id, metadata = self._jobs.pop(best_idx)
        return job_id, metadata

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._jobs:
            return None
        best_idx = min(range(len(self._jobs)), key=lambda i: (self._jobs[i][0], self._jobs[i][1]))
        _, _, job_id, metadata = self._jobs[best_idx]
        return job_id, metadata

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by id. Returns True if found and removed."""
        for i, entry in enumerate(self._jobs):
            if entry[2] == job_id:
                self._jobs.pop(i)
                return True
        return False

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def clear(self) -> None:
        self._jobs.clear()


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # ('critical', {'type': 'critical'})
    print(queue.get_next_job())  # ('high', {'type': 'high'})
    print(queue.get_next_job())  # ('normal', {'type': 'normal'})
    print(queue.get_next_job())  # None