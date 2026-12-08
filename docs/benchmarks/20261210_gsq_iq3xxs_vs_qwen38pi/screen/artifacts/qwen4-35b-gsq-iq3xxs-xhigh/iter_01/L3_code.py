from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple

Job = Tuple[str, Dict[str, Any]]


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal   (default)
        1 -> High
        2 -> Critical

    Higher priority values are dequeued first; jobs sharing the same
    priority are dequeued in FIFO (insertion) order.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2
    MIN_PRIORITY: int = 0

    def __init__(self, default_priority: int = NORMAL) -> None:
        # heap entries: (-priority, sequence, job_id, payload)
        # sequence guarantees FIFO among equal priorities.
        self._heap: List[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()
        self._default_priority = self._normalize_priority(default_priority)
        self._pending: Dict[str, None] = {}
        self._cancelled: set[str] = set()
        self._total_added = 0
        self._total_processed = 0

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < JobQueue.MIN_PRIORITY:
            raise ValueError(f"priority must be >= {JobQueue.MIN_PRIORITY}, got {priority}")
        return priority

    def _skip_cancelled(self) -> None:
        while self._heap and self._heap[0][2] in self._cancelled:
            heapq.heappop(self._heap)
            self._cancelled.discard(self._heap[0][2] if self._heap else "")
        self._cancelled &= {job_id for _n, _s, job_id, _p in self._heap}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, payload: Dict[str, Any], priority: int = NORMAL) -> str:
        """Enqueue a job. Returns the job id."""
        prio = self._normalize_priority(priority) if priority is not None else self._default_priority
        if job_id in self._pending:
            raise ValueError(f"duplicate job id: {job_id!r}")
        seq = next(self._counter)
        self._pending[job_id] = None
        heapq.heappush(self._heap, (-prio, seq, job_id, payload))
        self._total_added += 1
        return job_id

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest-priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
        while self._heap:
            _neg_prio, _seq, job_id, payload = heapq.heappop(self._heap)
            if job_id in self._cancelled:
                self._cancelled.discard(job_id)
                self._pending.pop(job_id, None)
                continue
            self._pending.pop(job_id, None)
            self._total_processed += 1
            return job_id, payload
        return None

    def peek_next_job(self) -> Optional[Job]:
        """Return the next job without removing it."""
        for _neg_prio, _seq, job_id, payload in sorted(self._heap):
            if job_id not in self._cancelled:
                return job_id, payload
        return None

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. True if it was pending."""
        if job_id in self._pending:
            self._pending.pop(job_id, None)
            self._cancelled.add(job_id)
            return True
        return False

    def reprioritize(self, job_id: str, priority: int) -> bool:
        """Change the priority of a pending job. True if changed."""
        if job_id not in self._pending or job_id in self._cancelled:
            return False
        prio = self._normalize_priority(priority)
        rebuilt: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for neg_prio, seq, jid, payload in self._heap:
            if jid == job_id:
                neg_prio = -prio
            rebuilt.append((neg_prio, seq, jid, payload))
        self._heap = rebuilt
        heapq.heapify(self._heap)
        return True

    def jobs(self) -> List[Job]:
        """Snapshot of pending jobs in scheduling order."""
        self._skip_cancelled()
        return [(job_id, payload) for _n, _s, job_id, payload in sorted(self._heap)]

    def priority_counts(self) -> Dict[int, int]:
        self._skip_cancelled()
        counts: Dict[int, int] = {}
        for neg_prio, _s, _j, _p in self._heap:
            counts[-neg_prio] = counts.get(-neg_prio, 0) + 1
        return counts

    def clear(self) -> None:
        self._heap.clear()
        self._pending.clear()
        self._cancelled.clear()

    # ------------------------------------------------------------------
    # dunders
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._pending)

    def __bool__(self) -> bool:
        return bool(self._pending)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._pending and job_id not in self._cancelled

    def __iter__(self) -> Iterator[Job]:
        return iter(self.jobs())

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self)} counts={self.priority_counts()}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)