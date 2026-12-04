from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Dict, List, Optional, Tuple

Job = Tuple[str, dict]

NORMAL = 0
HIGH = 1
CRITICAL = 2
PRIORITIES = (NORMAL, HIGH, CRITICAL)


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first (0=Normal, 1=High, 2=Critical).
    Jobs sharing the same priority are served in FIFO order.
    """

    def __init__(self) -> None:
        self._heap: List[Tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._index: Dict[str, Tuple[int, int, str, dict]] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ add

    def add_job(
        self,
        job_id: str,
        payload: dict | None = None,
        priority: int = NORMAL,
    ) -> str:
        """Add a job. Returns the job id."""
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {PRIORITIES}, got {priority}")

        payload = dict(payload or {})

        with self._lock:
            if job_id in self._index:
                raise ValueError(f"duplicate job id: {job_id!r}")
            entry = (-priority, next(self._counter), job_id, payload)
            heapq.heappush(self._heap, entry)
            self._index[job_id] = entry
            return job_id

    def add_jobs(
        self, jobs: List[Tuple[str, dict] | Tuple[str, dict, int]]
    ) -> List[str]:
        return [self.add_job(job_id, payload, *(p[2:3] if len(p) > 2 else (NORMAL,)))
                for job_id, payload, *p in ((j[0], j[1], j[2] if len(j) > 2 else NORMAL) for j in jobs)]

    # ----------------------------------------------------------------- read

    def peek_next_job(self) -> Optional[Job]:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = self._heap[0]
            return job_id, dict(payload)

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest priority job (FIFO within a priority)."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, payload = heapq.heappop(self._heap)
            self._index.pop(job_id, None)
            return job_id, payload

    # Alias kept for readability.
    next_job = get_next_job

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            entry = self._index.get(job_id)
            return None if entry is None else (entry[2], dict(entry[3]))

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            entry = self._index.pop(job_id, None)
            if entry is None:
                return False
            try:
                self._heap.remove(entry)
                heapq.heapify(self._heap)
            except ValueError:
                pass
            return True

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._index.clear()

    def requeue(self, job_id: str, priority: int = NORMAL) -> bool:
        """Re-add a previously retrieved job, optionally with a new priority."""
        with self._lock:
            entry = self._index.pop(job_id, None)
            payload = entry[3] if entry else None
        if payload is None:
            return False
        self.add_job(job_id, payload, priority)
        return True

    # --------------------------------------------------------------- stats

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    @property
    def size(self) -> int:
        return len(self)

    def is_empty(self) -> bool:
        return len(self) == 0

    def jobs(self, by_priority: bool = False) -> List[Job]:
        """All queued jobs, in processing order (highest priority first)."""
        with self._lock:
            if by_priority:
                ordered = heapq.nlargest(
                    len(self._heap), self._heap, key=lambda e: (-e[0], e[1])
                )
            else:
                ordered = sorted(self._heap, key=lambda e: (-e[0], e[1]))
            return [(job_id, dict(payload)) for _, _, job_id, payload in ordered]

    def counts_by_priority(self) -> Dict[int, int]:
        with self._lock:
            counts = {p: 0 for p in PRIORITIES}
            for neg_p, _, _, _ in self._heap:
                counts[-neg_p] += 1
            return counts

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self)} counts={self.counts_by_priority()}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    print([queue.get_next_job() for _ in range(len(queue))])