from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Job:
    """A queued unit of work with an execution priority."""

    job_id: str
    payload: dict[str, Any]
    priority: int = 0
    sequence: int = 0

    # Higher priority first; ties broken by insertion order (FIFO).
    def sort_key(self) -> tuple[int, int]:
        return (-self.priority, self.sequence)


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first; jobs with equal priority
    preserve FIFO order.
    """

    MAX_PRIORITY = 2
    DEFAULT_PRIORITY = 0

    def __init__(self) -> None:
        self._heap: list[Job] = []
        self._sequence: int = 0

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_priority(priority: int) -> int:
        try:
            priority = int(priority)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"priority must be an integer, got {priority!r}") from exc
        if not 0 <= priority <= JobQueue.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between 0 and {JobQueue.MAX_PRIORITY}, got {priority}"
            )
        return priority

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> str:
        """Enqueue a job. Returns the assigned job id."""
        priority = self._validate_priority(priority)
        if not isinstance(job_id, str):
            job_id = str(job_id)
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")

        self._sequence += 1
        job = Job(job_id=job_id, payload=payload, priority=priority, sequence=self._sequence)
        heapq.heappush(self._heap, (job.sort_key(), self._sequence, job))
        return job_id

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Highest priority job without removing it."""
        if not self._heap:
            return None
        job = self._heap[0][2]
        return job.job_id, job.payload

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job (FIFO within a priority)."""
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)[2]
        return job.job_id, job.payload

    def __len__(self) -> int:
        return len(self._heap)

    @property
    def is_empty(self) -> bool:
        return not self._heap

    def drain(self):
        """Yield every job in processing order, emptying the queue."""
        while self._heap:
            yield self.get_next_job()


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)