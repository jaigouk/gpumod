"""A small, composable job queue built on top of a retry policy.

Three cooperating pieces:
    * ``Job``         -- plain data container (dataclass).
    * ``RetryPolicy`` -- owns all retry logic (with backoff hook, no sleeping).
    * ``JobQueue``    -- owns the jobs and *delegates* retries to ``RetryPolicy``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or ``max_attempts`` is reached.

    No sleeping is performed -- backoff is intentionally a no-op hook so the
    policy stays fast and deterministic under test.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def backoff(self, attempt: int) -> float:
        """Backoff delay for a failed attempt (seconds). Never actually slept."""
        return 0.0

    def run(self, fn: Callable, data: Any = None) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                self.backoff(attempts)  # no-op: never sleeps
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of ``Job`` objects that composes a ``RetryPolicy``."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []  # (-priority, seq, job_id)
        self._counter: int = 0

    # ------------------------------------------------------------------ enqueue

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. FIFO order is preserved within the same priority."""
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority

        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    # ------------------------------------------------------------------ dequeue

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return ``(id, data)`` of the highest-priority job, else ``None``."""
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is None:  # stale entry (job replaced or removed)
                continue
            return job.id, job.data
        return None

    # ------------------------------------------------------------------ execute

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id``; retries are handled by ``RetryPolicy``."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += max(attempts - 1, 0)
        return success

    # ------------------------------------------------------------------ helpers

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    @property
    def is_empty(self) -> bool:
        return not self._jobs

    def clear(self) -> None:
        self._jobs.clear()
        self._heap.clear()
        self._counter = 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JobQueue(jobs={len(self._jobs)}, policy={self.retry_policy!r})"