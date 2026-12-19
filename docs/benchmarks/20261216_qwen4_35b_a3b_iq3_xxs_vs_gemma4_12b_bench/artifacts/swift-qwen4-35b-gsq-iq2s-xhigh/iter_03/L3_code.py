from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable, Iterator, Optional, Tuple


class JobQueue:
    """Priority-based job queue.

    Higher priority jobs are processed first; jobs sharing a priority keep FIFO order.

    Priority levels: 0 = Normal (default), 1 = High, 2 = Critical
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[Tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._cancelled: set[str] = set()

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` values are dequeued first."""
        heapq.heappush(self._heap, (-int(priority), next(self._counter), job_id, payload))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return (job_id, payload) of the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        neg_prio, _, job_id, payload = heapq.heappop(self._heap)
        if job_id in self._cancelled:
            self._cancelled.discard(job_id)
            return self.get_next_job()
        return job_id, payload

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        if job_id in self._cancelled:
            return None
        return job_id, payload

    # ------------------------------------------------------------- utilities

    def remove_job(self, job_id: str) -> bool:
        """Cancel a queued job (lazily skipped on dequeue)."""
        present = any(jid == job_id for _, _, jid, _ in self._heap)
        if present:
            self._cancelled.add(job_id)
        return present

    def jobs(self) -> list[Tuple[str, dict, int]]:
        """All queued jobs in processing order, without consuming them."""
        return [
            (jid, payload, -neg_prio)
            for neg_prio, _, jid, payload in self._heap
            if jid not in self._cancelled
        ]

    def run(self, handler: Callable[[str, dict], Any]) -> dict[str, Any]:
        """Drain the queue, invoking `handler(job_id, payload)` for each job."""
        results: dict[str, Any] = {}
        while True:
            job = self.get_next_job()
            if job is None:
                break
            job_id, payload = job
            results[job_id] = handler(job_id, payload)
        return results

    def __iter__(self) -> Iterator[Tuple[str, dict, int]]:
        return iter(self.jobs())

    def __len__(self) -> int:
        return len(self.jobs())

    def __bool__(self) -> bool:
        return bool(self.jobs())

    def clear(self) -> None:
        self._heap.clear()
        self._cancelled.clear()

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    order = [queue.get_next_job() for _ in range(len(queue))]
    print([jid for jid, _ in order if jid])  # critical, high, normal, normal2