from __future__ import annotations

import heapq
import itertools
from typing import Any, Optional

_PRIORITY_ALIASES = {"normal": 0, "high": 1, "critical": 2}


def _normalize_priority(priority: Any) -> int:
    if isinstance(priority, bool):
        raise TypeError("priority must be an int or a priority name")
    if isinstance(priority, str):
        key = priority.strip().lower()
        if key not in _PRIORITY_ALIASES:
            raise ValueError(f"unknown priority name: {priority!r}")
        return _PRIORITY_ALIASES[key]
    return int(priority)


class JobQueue:
    """Priority job queue: higher priority first, FIFO within equal priority."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._priorities: dict[str, int] = {}

    # ---------------- core API ----------------

    def add_job(self, job_id: str, payload: dict, priority: int | str = 0) -> str:
        if job_id in self._priorities:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        level = _normalize_priority(priority)
        self._priorities[job_id] = level
        heapq.heappush(self._heap, (-level, next(self._counter), job_id, payload))
        return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._priorities.pop(job_id, None)
        return job_id, payload

    def peek(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    # ---------------- helpers ----------------

    def priority_of(self, job_id: str) -> Optional[int]:
        return self._priorities.get(job_id)

    def remove_job(self, job_id: str) -> Optional[tuple[str, dict]]:
        for i, (_, _, jid, payload) in enumerate(self._heap):
            if jid == job_id:
                self._heap.pop(i)
                heapq.heapify(self._heap)
                self._priorities.pop(job_id, None)
                return job_id, payload
        return None

    def jobs(self) -> list[tuple[str, dict, int]]:
        """All jobs in processing order (no removal)."""
        return [(jid, p, self._priorities[jid])
                for _, _, jid, p in sorted(self._heap)]

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._priorities.clear()

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self)}>"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    while (job := queue.get_next_job()) is not None:
        print(job)