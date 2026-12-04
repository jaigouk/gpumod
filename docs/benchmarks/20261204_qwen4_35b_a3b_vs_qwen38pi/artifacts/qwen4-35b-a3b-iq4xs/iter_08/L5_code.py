"""A small, composable job queue.

Three units of behaviour, each with a single responsibility:

* ``Job``         -- the unit of work (pure data).
* ``RetryPolicy`` -- retry-with-backoff execution semantics.
* ``JobQueue``    -- priority/FIFO scheduling, composed on top of a policy.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of queued work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def bump_retries(self, amount: int = 1) -> int:
        self.retries += amount
        return self.retries


class RetryPolicy:
    """Runs a callable, retrying on any exception until it succeeds.

    ``max_attempts`` counts total invocations (the first try plus retries).
    No sleeping happens here -- backoff timing is deliberately out of scope.
    """

    __slots__ = ("max_attempts",)

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts: int = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:  # noqa: BLE001 -- policy is exception-agnostic
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority scheduler with FIFO tie-breaking, composed on a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._pending: set[str] = set()
        self._counter = itertools.count()
        self.results: dict[str, bool] = {}

    # ------------------------------------------------------------------ API

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @retry_policy.setter
    def retry_policy(self, policy: RetryPolicy) -> None:
        self._retry_policy = policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=dict(data), priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = dict(data)
            job.priority = priority
            job.retries = 0
        if job_id in self._pending:
            return
        self._pending.add(job_id)
        heapq.heappush(self._heap, (priority, next(self._counter), job_id))

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as ``(id, data)``."""
        while self._heap:
            _priority, _seq, job_id = heapq.heappop(self._heap)
            if job_id not in self._pending:
                continue
            self._pending.discard(job_id)
            job = self._jobs.get(job_id)
            if job is not None:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        self._pending.discard(job_id)
        self._pending = {jid for jid in self._pending if jid in self._jobs}

        success, attempts = self._retry_policy.run(processor, job.data)
        job.bump_retries(attempts - 1)
        self.results[job_id] = success
        if success:
            self._jobs.pop(job_id, None)
        return success

    # ------------------------------------------------------------ helpers

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"JobQueue(pending={len(self._pending)}, "
            f"jobs={len(self._jobs)}, policy={self._retry_policy!r})"
        )