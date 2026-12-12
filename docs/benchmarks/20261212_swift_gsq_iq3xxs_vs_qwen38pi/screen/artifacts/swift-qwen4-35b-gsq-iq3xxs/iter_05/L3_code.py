from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Iterator


@dataclass(frozen=True)
class Job:
    """Immutable record of a queued job."""

    job_id: str
    payload: dict[str, Any]
    priority: int = 0
    sequence: int = 0

    def as_tuple(self) -> tuple[str, dict[str, Any]]:
        return self.job_id, self.payload

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"<Job {self.job_id} priority={self.priority} seq={self.sequence}>"


class JobQueue:
    """Priority queue: higher priority first, FIFO within the same priority."""

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    VALID_PRIORITIES = (0, 1, 2)

    def __init__(self, jobs: Iterable[tuple[str, dict]] | None = None) -> None:
        # heap entries: (-priority, sequence, Job)  -> max-priority via min-heap
        self._heap: list[tuple[int, int, Job]] = []
        self._counter = itertools.count()
        if jobs:
            for job_id, payload in jobs:
                self.add_job(job_id, payload)

    # ------------------------------------------------------------------ core
    def add_job(
        self,
        job_id: str,
        payload: dict[str, Any] | None = None,
        priority: int = 0,
    ) -> Job:
        """Enqueue a job. Higher `priority` runs first; ties keep FIFO order."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < 0:
            raise ValueError(f"priority must be >= 0, got {priority}")

        job = Job(
            job_id=job_id,
            payload=payload,
            priority=priority,
            sequence=next(self._counter),
        )
        heapq.heappush(self._heap, (-priority, job.sequence, job))
        return job

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest priority job as (job_id, payload)."""
        job = self.pop_job()
        return None if job is None else job.as_tuple()

    def pop_job(self) -> Job | None:
        """Remove and return the highest priority Job (full record)."""
        if not self._heap:
            return None
        _, _, job = heapq.heappop(self._heap)
        return job

    def peek(self) -> Job | None:
        """Return the highest priority Job without removing it."""
        return self._heap[0][2] if self._heap else None

    def remove_job(self, job_id: str) -> bool:
        """Remove a pending job by id. Returns True if it was found."""
        for index, (_, _, job) in enumerate(self._heap):
            if job.job_id == job_id:
                self._heap.pop(index)
                heapq.heapify(self._heap)
                return True
        return False

    def run(self, handler: Callable[[Job], Any]) -> list[Any]:
        """Process all jobs, highest priority first, returning handler results."""
        results: list[Any] = []
        while self._heap:
            job = self.pop_job()
            if job is not None:
                results.append(handler(job))
        return results

    # ------------------------------------------------------------- helpers
    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __iter__(self) -> Iterator[Job]:
        """Yield jobs in processing order without consuming the queue."""
        ordered = sorted(self._heap, key=lambda entry: (entry[0], entry[1]))
        for _, _, job in ordered:
            yield job

    def __contains__(self, job_id: object) -> bool:
        return any(job.job_id == job_id for _, _, job in self._heap)

    def __repr__(self) -> str:  # pragma: no cover - display only
        order = ", ".join(str(job.job_id) for job in self)
        return f"JobQueue({len(self)} jobs: {order})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})  # FIFO after "normal"

    while (item := queue.get_next_job()) is not None:
        job_id, payload = item
        print(job_id, payload)