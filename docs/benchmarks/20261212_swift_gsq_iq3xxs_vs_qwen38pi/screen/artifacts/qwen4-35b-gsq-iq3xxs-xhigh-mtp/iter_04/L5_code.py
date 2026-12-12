"""A small, composable job queue built only on the standard library."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A unit of work handled by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff semantics, without any real sleeping."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data: Any = None) -> tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    break
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RetryPolicy(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of :class:`Job` objects that delegate retrying to a policy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter: Any = itertools.count()

    # -- producers ---------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add (or replace) a job; higher priority runs first, FIFO within a tier."""
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    # -- inspection --------------------------------------------------------
    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Peek at the highest-priority pending job without removing it."""
        job = self._peek()
        return None if job is None else (job.id, job.data)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        self._prune()
        return len(self._jobs)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(pending={len(self)}, max_attempts={self.retry_policy.max_attempts})"

    # -- execution ---------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)

        if success:
            self._remove(job_id)
        return success

    # -- internals ---------------------------------------------------------
    def _prune(self) -> None:
        while self._heap and self._heap[0][2] not in self._jobs:
            heapq.heappop(self._heap)

    def _peek(self) -> Optional[Job]:
        self._prune()
        if not self._heap:
            return None
        return self._jobs.get(self._heap[0][2])

    def _remove(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._prune()


if __name__ == "__main__":  # pragma: no cover - tiny smoke test
    queue = JobQueue(RetryPolicy(max_attempts=3))
    queue.add_job("low", {"n": 1}, priority=0)
    queue.add_job("high", {"n": 2}, priority=10)
    queue.add_job("early-high", {"n": 3}, priority=10)

    def ok(data):
        print("handled", data)

    def always_fails(data):
        raise RuntimeError("boom")

    print(queue.get_next_job())
    print(queue.process_job("high", ok))
    print(queue.process_job("low", ok))
    print(queue.process_job("early-high", ok))
    print(queue.process_job("missing", ok))
    print(queue.get_next_job())