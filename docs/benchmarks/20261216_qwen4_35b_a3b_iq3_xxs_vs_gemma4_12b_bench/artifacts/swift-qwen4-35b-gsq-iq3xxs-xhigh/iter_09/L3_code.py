from __future__ import annotations

import heapq
from itertools import count
from typing import Any

VALID_PRIORITIES: tuple[int, ...] = (0, 1, 2)
NORMAL, HIGH, CRITICAL = 0, 1, 2


class JobQueue:
    """Priority-based job queue.

    Higher priority is processed first; jobs of equal priority keep FIFO order.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = count()
        self._jobs: dict[str, tuple[int, dict]] = {}

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job id: {job_id!r}")
        if priority not in VALID_PRIORITIES:
            raise ValueError(
                f"invalid priority {priority!r}; expected one of {VALID_PRIORITIES}"
            )
        self._jobs[job_id] = (priority, payload)
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
            if job_id not in self._jobs:  # cancelled / already taken
                continue
            del self._jobs[job_id]
            return job_id, payload
        return None

    # ------------------------------------------------------------------ #
    # Extras
    # ------------------------------------------------------------------ #
    def peek(self) -> tuple[str, dict] | None:
        while self._heap:
            _neg_priority, _seq, job_id, payload = self._heap[0]
            if job_id not in self._jobs:
                heapq.heappop(self._heap)
                continue
            return job_id, payload
        return None

    def cancel_job(self, job_id: str) -> bool:
        return self._jobs.pop(job_id, None) is not None

    def jobs(self) -> list[tuple[str, int, dict]]:
        """Jobs in processing order: (job_id, priority, payload)."""
        return [
            (job_id, self._jobs[job_id][0], self._jobs[job_id][1])
            for job_id in (entry[2] for entry in self._heap)
            if job_id in self._jobs
        ]

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)