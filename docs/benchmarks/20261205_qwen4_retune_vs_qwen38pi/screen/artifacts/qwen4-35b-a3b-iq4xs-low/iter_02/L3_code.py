import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 - Normal (default)
        1 - High
        2 - Critical

    Higher priority jobs are returned first; jobs of equal priority keep FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    PRIORITIES = (NORMAL, HIGH, CRITICAL)

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._jobs: dict[str, dict] = {}
        self._index: dict[str, tuple[int, int]] = {}  # job_id -> (priority, seq)

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        """Add a job with the given priority and return its job id."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority not in self.PRIORITIES:
            raise ValueError(
                f"priority must be one of {self.PRIORITIES}, got {priority!r}"
            )
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        seq = next(self._counter)
        self._jobs[job_id] = payload
        self._index[job_id] = (priority, seq)
        # Min-heap on (-priority, seq) -> highest priority, then earliest added.
        heapq.heappush(self._heap, (-priority, seq, job_id, payload))
        return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return (job_id, payload) of the highest priority job."""
        while self._heap:
            neg_priority, seq, job_id, payload = heapq.heappop(self._heap)
            if self._index.get(job_id) != (neg_priority * -1, seq):
                continue  # stale entry
            del self._index[job_id]
            if self._jobs.get(job_id) is not payload:
                continue  # stale entry
            del self._jobs[job_id]
            return job_id, payload
        return None

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        while self._heap:
            neg_priority, seq, job_id, payload = self._heap[0]
            if self._index.get(job_id) != (-neg_priority, seq):
                heapq.heappop(self._heap)
                continue
            return job_id, payload
        return None

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. Returns True if it was removed."""
        key = self._index.pop(job_id, None)
        if key is None or job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        # Lazy deletion: stale heap entries are skipped in get_next_job().
        return True

    def process_all(self, handler) -> list[tuple[str, Any]]:
        """Run handler(job_id, payload) for every job, highest priority first."""
        results = []
        job = self.get_next_job()
        while job is not None:
            results.append((job[0], handler(job[0], job[1])))
            job = self.get_next_job()
        return results

    # ------------------------------------------------------------- helpers

    def __len__(self) -> int:
        return len(self._jobs)

    def is_empty(self) -> bool:
        return not self._jobs

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def jobs(self) -> list[tuple[str, dict]]:
        """Pending jobs in the order they would be processed."""
        return sorted(
            ((jid, self._jobs[jid]) for jid in self._jobs),
            key=lambda item: self._index[item[0]],
        )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"JobQueue(size={len(self._jobs)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    while (job := queue.get_next_job()) is not None:
        print(job)