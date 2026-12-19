from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=False)
class Job:
    job_id: str
    payload: dict
    priority: int
    sequence: int  # insertion order tiebreaker (FIFO within same priority)


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = Normal, 1 = High, 2 = Critical.
    Higher priority jobs are dequeued first; equal-priority jobs
    preserve FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    VALID_PRIORITIES = (NORMAL, HIGH, CRITICAL)

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []  # (-priority, seq, id, payload)
        self._seq: int = 0
        self._jobs: dict[str, Job] = {}

    def add_job(
        self,
        job_id: str,
        payload: dict,
        priority: int = 0,
    ) -> str:
        """Enqueue a job. Returns the job id."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if priority not in self.VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {self.VALID_PRIORITIES}, got {priority!r}")

        seq = self._seq
        self._seq += 1
        self._jobs[job_id] = Job(job_id=job_id, payload=payload, priority=priority, sequence=seq)
        heapq.heappush(self._heap, (-priority, seq, job_id, payload))
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job as (job_id, payload)."""
        if not self._heap:
            return None

        _, _, job_id, payload = heapq.heappop(self._heap)
        job = self._jobs.pop(job_id, None)
        if job is None:  # defensive: payload was mutated/removed elsewhere
            return None
        return job.job_id, job.payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()
        self._seq = 0

    def drain(self) -> list[tuple[str, dict]]:
        """Pop all jobs in scheduling order."""
        return [self.get_next_job() for _ in range(len(self))]

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job[0], job[1]["type"])