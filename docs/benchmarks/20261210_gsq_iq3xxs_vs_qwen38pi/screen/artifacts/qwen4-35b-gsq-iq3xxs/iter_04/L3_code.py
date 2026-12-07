from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple

NORMAL = 0
HIGH = 1
CRITICAL = 2

PRIORITY_NAMES: Dict[int, str] = {
    NORMAL: "normal",
    HIGH: "high",
    CRITICAL: "critical",
}


class JobQueue:
    """Priority-based job queue.

    Higher priority numbers are served first (0=Normal, 1=High, 2=Critical).
    Jobs sharing the same priority are served in FIFO order.
    """

    __slots__ = ("_heap", "_jobs", "_counter")

    def __init__(self) -> None:
        # heap entries: (-priority, sequence, uid) -> max-heap on priority, FIFO on ties
        self._heap: List[Tuple[int, int, int]] = []
        self._jobs: Dict[int, Tuple[str, dict]] = {}
        self._counter = itertools.count()

    # ------------------------------------------------------------------ add
    def add_job(
        self,
        job_id: str,
        payload: Optional[dict] = None,
        priority: int = NORMAL,
    ) -> int:
        """Enqueue a job. Returns the internal unique id of the job."""
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")

        uid = next(self._counter)
        self._jobs[uid] = (job_id, payload if payload is not None else {})
        heapq.heappush(self._heap, (-priority, uid, uid))
        return uid

    # ------------------------------------------------------------- retrieve
    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, uid = self._heap[0]
        job_id, payload = self._jobs[uid]
        return job_id, payload

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest-priority job (FIFO within a priority)."""
        while self._heap:
            _, _, uid = heapq.heappop(self._heap)
            if uid in self._jobs:          # skip cancelled entries
                job_id, payload = self._jobs.pop(uid)
                return job_id, payload
        return None

    def peek_priority(self) -> Optional[int]:
        if not self._heap:
            return None
        return -self._heap[0][0]

    # --------------------------------------------------------------- cancel
    def cancel_job(self, job_id: str) -> bool:
        """Remove all pending jobs with the given job_id. Returns True if any removed."""
        removed = False
        for uid, (jid, _) in list(self._jobs.items()):
            if jid == job_id:
                del self._jobs[uid]
                removed = True
        # heap entries for removed uids are lazily skipped on pop
        return removed

    def requeue_job(self, uid: int, priority: int) -> bool:
        """Re-enqueue a pending job with a new priority."""
        if uid not in self._jobs:
            return False
        heapq.heappush(self._heap, (-priority, uid, uid))
        return True

    # --------------------------------------------------------------- status
    def __len__(self) -> int:
        return len(self._jobs)

    def is_empty(self) -> bool:
        return not self._jobs

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def priority_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        _, _, uid = (0, 0, -1)
        for neg_prio, _, u in self._heap:
            if u in self._jobs:
                counts[-neg_prio] = counts.get(-neg_prio, 0) + 1
        del uid
        return counts

    def __iter__(self) -> Iterator[Tuple[str, dict]]:
        """Iterate over jobs in scheduling order (does not dequeue)."""
        ordered = sorted(self._heap, key=lambda e: (-e[0], e[1]))
        for _, _, uid in ordered:
            if uid in self._jobs:
                yield self._jobs[uid]

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<JobQueue size={len(self)} levels={sorted(self.priority_counts(), reverse=True)}>"