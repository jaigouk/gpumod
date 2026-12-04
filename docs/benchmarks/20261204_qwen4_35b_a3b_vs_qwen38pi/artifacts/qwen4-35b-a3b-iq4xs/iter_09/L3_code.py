from __future__ import annotations

import heapq
import itertools
from typing import Any, Iterable, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first; jobs with equal priority are
    processed in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    PRIORITIES = {"normal": 0, "high": 1, "critical": 2}

    def __init__(self, jobs: Optional[Iterable[tuple[str, dict, int]]] = None) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()  # tie-breaker preserving FIFO order
        self._index: dict[str, tuple[int, dict]] = {}  # job_id -> (priority, payload)
        if jobs:
            for job_id, payload, priority in jobs:
                self.add_job(job_id, payload, priority)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _coerce_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        return priority

    def _entry(self, priority: int, job_id: str) -> tuple[int, int, str, dict]:
        return (-priority, next(self._counter), job_id, self._index[job_id][1])

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        """Add a job with an optional priority (default 0 = normal)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")

        priority = self._coerce_priority(priority)

        if job_id in self._index:  # re-prioritizing an existing job
            self._index[job_id] = (priority, payload)
            heapq.heapify(self._heap)
            self._heap = [self._entry(p, jid) for jid, (p, _) in self._index.items()]
            heapq.heapify(self._heap)
        else:
            self._index[job_id] = (priority, payload)
            heapq.heappush(self._heap, self._entry(priority, job_id))
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload)."""
        while self._heap:
            neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
            entry = self._index.get(job_id)
            if entry is None or entry[1] is not payload:
                continue  # stale / cancelled entry
            del self._index[job_id]
            return job_id, payload
        return None

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        for neg_priority, _seq, job_id, payload in sorted(self._heap):
            entry = self._index.get(job_id)
            if entry is not None and entry[1] is payload:
                return job_id, payload
        return None

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. Returns True if it was still queued."""
        if job_id in self._index:
            del self._index[job_id]
            return True
        return False

    def set_priority(self, job_id: str, priority: int) -> bool:
        priority = self._coerce_priority(priority)
        if job_id not in self._index:
            return False
        self._index[job_id] = (priority, self._index[job_id][1])
        self._heap = [self._entry(p, jid) for jid, (p, _) in self._index.items()]
        heapq.heapify(self._heap)
        return True

    def priority_of(self, job_id: str) -> int | None:
        entry = self._index.get(job_id)
        return entry[0] if entry else None

    def __len__(self) -> int:
        return len(self._index)

    def is_empty(self) -> bool:
        return not self._index

    def jobs_by_priority(self) -> dict[int, list[str]]:
        """Job ids grouped by priority, highest priority first, FIFO within group."""
        buckets: dict[int, list[str]] = {}
        for neg_priority, seq, job_id, payload in sorted(self._heap):
            entry = self._index.get(job_id)
            if entry is not None and entry[1] is payload:
                buckets.setdefault(-neg_priority, []).append(job_id)
        return dict(sorted(buckets.items(), reverse=True))

    def drain(self) -> list[tuple[str, dict]]:
        """Pop all jobs in priority order."""
        result = []
        while (job := self.get_next_job()) is not None:
            result.append(job)
        return result

    def __repr__(self) -> str:
        return f"JobQueue({len(self)} jobs pending)"