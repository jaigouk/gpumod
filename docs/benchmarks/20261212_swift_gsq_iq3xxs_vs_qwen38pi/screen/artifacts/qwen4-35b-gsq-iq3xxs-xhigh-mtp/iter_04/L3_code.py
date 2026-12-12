from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple

Job = Tuple[str, Dict[str, Any]]


class JobQueue:
    """Priority job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority values are dispatched first; ties are broken FIFO.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    VALID_PRIORITIES = (NORMAL, HIGH, CRITICAL)

    __slots__ = ("_heap", "_counter", "_jobs", "_size")

    def __init__(self) -> None:
        self._heap: List[Tuple[int, int, Dict[str, Any]]] = []
        self._counter = itertools.count()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._size: int = 0

    # ------------------------------------------------------------------ core

    def add_job(
        self,
        job_id: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = 0,
    ) -> str:
        """Enqueue a job. Returns the job_id."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")

        entry: Dict[str, Any] = {
            "job_id": job_id,
            "payload": dict(payload) if payload else {},
            "priority": priority,
            "seq": next(self._counter),   # FIFO tie-breaker
            "cancelled": False,
        }
        heapq.heappush(self._heap, (-priority, entry["seq"], entry))
        self._jobs[job_id] = entry
        self._size += 1
        return job_id

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest-priority job, or None if empty."""
        while self._heap:
            _, _, entry = heapq.heappop(self._heap)
            if entry["cancelled"]:
                continue
            self._size -= 1
            self._jobs.pop(entry["job_id"], None)
            return entry["job_id"], entry["payload"]
        return None

    def peek_next_job(self) -> Optional[Job]:
        """Return the highest-priority job without removing it."""
        for _, _, entry in sorted(self._heap, key=lambda e: (e[0], e[1])):
            if not entry["cancelled"]:
                return entry["job_id"], entry["payload"]
        return None

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job (lazy deletion). Returns True if found."""
        entry = self._jobs.get(job_id)
        if entry is None or entry["cancelled"]:
            return False
        entry["cancelled"] = True
        self._size -= 1
        return True

    def find_job(self, job_id: str) -> Optional[Job]:
        entry = self._jobs.get(job_id)
        if entry is None or entry["cancelled"]:
            return None
        return entry["job_id"], entry["payload"]

    def get_priority(self, job_id: str) -> Optional[int]:
        entry = self._jobs.get(job_id)
        return None if entry is None or entry["cancelled"] else entry["priority"]

    # --------------------------------------------------------------- helpers

    def jobs(self) -> List[Tuple[str, Dict[str, Any], int]]:
        """Snapshot of pending jobs in dispatch order."""
        out = []
        for _, _, entry in sorted(self._heap, key=lambda e: (e[0], e[1])):
            if not entry["cancelled"]:
                out.append((entry["job_id"], entry["payload"], entry["priority"]))
        return out

    def run(self, handler) -> int:
        """Dispatch every pending job through `handler(job_id, payload)`.

        Returns the number of jobs processed.
        """
        count = 0
        while self._heap:
            job = self.get_next_job()
            if job is None:
                break
            handler(job[0], job[1])
            count += 1
        return count

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()
        self._size = 0

    # ---------------------------------------------------------------- dunder

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __iter__(self) -> Iterator[Job]:
        for job_id, payload, _ in self.jobs():
            yield job_id, payload

    def is_empty(self) -> bool:
        return self._size == 0

    def __repr__(self) -> str:
        return f"JobQueue(pending={self._size})"