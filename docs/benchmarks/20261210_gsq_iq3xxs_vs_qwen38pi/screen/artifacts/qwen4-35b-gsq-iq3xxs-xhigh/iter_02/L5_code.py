"""A small, composable job queue built from Job, RetryPolicy and JobQueue.

Only the standard library is used.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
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
    """Retry-with-backoff policy.

    Runs ``fn(data)`` and retries on *any* exception until it succeeds or
    ``max_attempts`` attempts have been made.  Backoff is modelled but never
    actually slept (no time is wasted).
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))
        self.last_error: Optional[BaseException] = None

    def backoff(self, attempt: int) -> float:
        """Backoff that *would* be applied after the given attempt (never slept)."""
        return float(2 ** max(attempt - 1, 0))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Return ``(success, attempts_made)``."""
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception as exc:  # noqa: BLE001 - retry on anything
                self.last_error = exc
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of :class:`Job` objects processed by a :class:`RetryPolicy`."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy: RetryPolicy = policy if policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._ready: List[Tuple[int, int, str]] = []  # (-priority, sequence, id)
        self._sequence: int = 0

    # ------------------------------------------------------------------ jobs
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._sequence += 1
        heapq.heappush(self._ready, (-priority, self._sequence, job_id))

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as ``(id, data)``.

        FIFO order is preserved among jobs sharing the same priority.
        """
        while self._ready:
            _neg_priority, _seq, job_id = heapq.heappop(self._ready)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            return job.id, job.data
        return None

    # ----------------------------------------------------------- processing
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a queued job using the composed :class:`RetryPolicy`."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Convenience: process the next ready job, if any."""
        next_item = self.get_next_job()
        if next_item is None:
            return None
        return self.process_job(next_item[0], processor)

    # ------------------------------------------------------------ inspect
    def __len__(self) -> int:
        return len(self._ready)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    @property
    def jobs(self) -> List[Job]:
        return list(self._jobs.values())

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JobQueue(pending={len(self._ready)}, policy={self.policy!r})"