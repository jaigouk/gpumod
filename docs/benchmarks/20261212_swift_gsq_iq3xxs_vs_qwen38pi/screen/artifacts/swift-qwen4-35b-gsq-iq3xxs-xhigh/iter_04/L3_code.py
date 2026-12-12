from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Iterator, Optional, Tuple

Job = Tuple[str, dict]

# Standard priority levels: 0 = Normal, 1 = High, 2 = Critical.
# Higher numeric values are always scheduled before lower ones.
NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """Priority-based job queue.

    Jobs are dispatched in descending priority order; jobs sharing the same
    priority are dispatched in FIFO order.
    """

    __slots__ = ("_buckets", "_count", "_seen")

    def __init__(self) -> None:
        # priority -> FIFO deque of (job_id, payload)
        self._buckets: Dict[int, Deque[Job]] = {}
        self._count = 0
        self._seen: set[str] = set()  # job_id -> enqueued, used by remove_job

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, payload: Optional[dict] = None,
                priority: int = NORMAL) -> None:
        """Enqueue a job with the given priority (default: 0 / Normal)."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")

        bucket = self._buckets.get(priority)
        if bucket is None:
            bucket = deque()
            self._buckets[priority] = bucket
        bucket.append((job_id, dict(payload) if payload is not None else {}))
        self._seen.add(job_id)
        self._count += 1

    # convenience aliases
    def add(self, job_id: str, payload: Optional[dict] = None,
            priority: int = NORMAL) -> None:
        self.add_job(job_id, payload, priority)

    def push(self, job_id: str, payload: Optional[dict] = None,
             priority: int = NORMAL) -> None:
        self.add_job(job_id, payload, priority)

    def get_next_job(self) -> Optional[Job]:
        """Remove and return the highest priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
        if not self._count:
            return None

        priority = max(self._buckets)
        job_id, payload = self._buckets[priority].popleft()
        self._count -= 1
        self._seen.discard(job_id)
        if not self._buckets[priority]:
            del self._buckets[priority]
        return job_id, payload

    def peek_next_job(self) -> Optional[Job]:
        """Return the job that would be dispatched next without removing it."""
        if not self._count:
            return None
        priority = max(self._buckets)
        return self._buckets[priority][0]

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job by id. Returns True if it was removed."""
        if job_id not in self._seen:
            return False
        for priority, bucket in list(self._buckets.items()):
            for index, (stored_id, _payload) in enumerate(bucket):
                if stored_id == job_id:
                    bucket.remove((stored_id, _payload))
                    del index
                    self._seen.discard(job_id)
                    self._count -= 1
                    if not bucket:
                        del self._buckets[priority]
                    return True
        return False

    def reprioritize(self, job_id: str, priority: int) -> bool:
        """Move a pending job to a different priority bucket."""
        if job_id not in self._seen:
            return False
        for level, bucket in list(self._buckets.items()):
            for index, (stored_id, payload) in enumerate(bucket):
                if stored_id == job_id:
                    bucket[index] = (job_id, payload)
                    bucket.remove((job_id, payload))
                    if not bucket:
                        del self._buckets[level]
                    self.add_job(job_id, payload, priority)
                    return True
        return False

    # ------------------------------------------------------------------ state

    def is_empty(self) -> bool:
        return self._count == 0

    def __bool__(self) -> bool:
        return self._count > 0

    def __len__(self) -> int:
        return self._count

    def size(self) -> int:
        return self._count

    def priority_counts(self) -> Dict[int, int]:
        return {p: len(b) for p, b in self._buckets.items()}

    def clear(self) -> None:
        self._buckets.clear()
        self._seen.clear()
        self._count = 0

    def drain(self) -> Iterator[Job]:
        """Yield all jobs in dispatch order, emptying the queue."""
        while self._count:
            job = self.get_next_job()
            if job is None:
                break
            yield job

    def __iter__(self) -> Iterator[Job]:
        return self.drain()

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={self._count}, priorities={self.priority_counts()})"