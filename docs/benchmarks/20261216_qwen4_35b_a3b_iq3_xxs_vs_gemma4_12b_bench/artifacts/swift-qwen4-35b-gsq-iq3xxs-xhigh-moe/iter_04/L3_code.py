from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Iterator

Priority = int


@dataclass(slots=True)
class Job:
    job_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: Priority = 0
    seq: int = 0
    cancelled: bool = False

    def sort_key(self) -> tuple[int, int]:
        return (-self.priority, self.seq)


class JobQueue:
    """Priority queue with FIFO tie-breaking inside each priority level."""

    NORMAL: Priority = 0
    HIGH: Priority = 1
    CRITICAL: Priority = 2

    def __init__(self) -> None:
        self._heap: list[tuple[tuple[int, int], str]] = []
        self._jobs: dict[str, Job] = {}
        self._seq: int = 0

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any] | None = None,
        priority: Priority = 0,
    ) -> Job:
        self._seq += 1
        job = Job(job_id, payload if payload is not None else {}, priority, self._seq)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (job.sort_key(), job_id))
        return job

    def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.cancelled:
            return False
        job.cancelled = True
        return True

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def peek(self) -> tuple[str, dict[str, Any]] | None:
        self._prune()
        if not self._heap:
            return None
        job_id = self._heap[0][1]
        job = self._jobs[job_id]
        return job.job_id, job.payload

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        self._prune()
        if not self._heap:
            return None
        job_id = heapq.heappop(self._heap)[1]
        job = self._jobs.pop(job_id)
        return job.job_id, job.payload

    def size(self) -> int:
        self._prune()
        return len(self._heap)

    def jobs(self) -> list[tuple[str, dict[str, Any], int]]:
        self._prune()
        return [
            (self._jobs[job_id].job_id, self._jobs[job_id].payload, self._jobs[job_id].priority)
            for _, job_id in self._heap
        ]

    def _prune(self) -> None:
        while self._heap and self._jobs[self._heap[0][1]].cancelled:
            heapq.heappop(self._heap)

    # ------------------------------------------------------------------ #
    # Dunders
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return self.size()

    def __bool__(self) -> bool:
        return bool(self.size())

    def __iter__(self) -> Iterator[tuple[str, dict[str, Any]]]:
        job = self.get_next_job()
        while job is not None:
            yield job
            job = self.get_next_job()

    def __contains__(self, job_id: object) -> bool:
        job = self._jobs.get(job_id)  # type: ignore[arg-type]
        return job is not None and not job.cancelled

    def __repr__(self) -> str:
        return f"<JobQueue size={self.size()}>"