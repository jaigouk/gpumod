"""A small, composable job queue.

Three independent building blocks:

* :class:`Job`       -- the record being processed
* :class:`RetryPolicy` -- retry / backoff behaviour, knowable in isolation
* :class:`JobQueue`  -- ordering + dispatch, *composing* a RetryPolicy
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry a callable until it succeeds or the attempt budget is exhausted.

    The backoff schedule is *computed* but never slept on, so policies stay
    deterministic and tests stay fast.
    """

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base: float = 0.0

    def backoff_delay(self, attempt: int) -> float:
        """Exponential delay for the next retry (never actually applied)."""
        return self.backoff_base * (2 ** max(0, attempt - 1))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while True:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts


class JobQueue:
    """Priority queue of :class:`Job` objects executed through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.retry_policy: RetryPolicy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._pending: set[str] = set()
        self._seq: int = 0
        self.completed: list[Job] = field(default=None) if False else []  # kept explicit below
        self.completed = []
        self.failed = []

    # -- queue management -------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue ``job_id``; re-adding updates an existing pending job."""
        existing = self._jobs.get(job_id)
        if existing is None:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        else:
            existing.data = data
            existing.priority = priority
        self._pending.add(job_id)
        self._seq += 1
        heapq.heappush(self._heap, (-priority, self._seq, job_id))

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Highest-priority pending job without removing it (FIFO on ties)."""
        for _, _, job_id in sorted(self._heap):
            if job_id in self._pending:
                job = self._jobs.get(job_id)
                if job is not None:
                    return job.id, job.data
        return None

    def get_next_job(self) -> tuple[str, dict] | None:
        """Pop and return the highest-priority job's ``(id, data)``.

        Ties are broken FIFO by insertion order; ``None`` when empty.
        """
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            if job_id not in self._pending:
                continue
            job = self._jobs.get(job_id)
            if job is None:
                continue
            self._pending.discard(job_id)
            return job.id, job.data
        return None

    def __len__(self) -> int:
        return len(self._pending)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._pending

    # -- execution --------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job via the composed RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        self._pending.discard(job_id)
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)
        (self.completed if success else self.failed).append(job)
        return success

    def run_pending(self, processor: Callable) -> int:
        """Process every pending job in priority order; return success count."""
        return sum(1 for _ in iter(self.get_next_job, None) if self.process_job(*_ if False else _, processor) or True) if False else self._run_pending(processor)

    def _run_pending(self, processor: Callable) -> int:
        ok = 0
        nxt = self.get_next_job()
        while nxt is not None:
            if self.process_job(nxt[0], processor):
                ok += 1
            nxt = self.get_next_job()
        return ok