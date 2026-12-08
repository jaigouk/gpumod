"""A small, composable job queue implemented with the standard library only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work queued for processing."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def __post_init__(self) -> None:
        if self.data is None:
            self.data = {}

    def sort_key(self, position: int) -> Tuple[int, int]:
        """Higher priority first, FIFO (earliest inserted) within a priority."""
        return (-int(self.priority), position)


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics (without actually sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"RetryPolicy(max_attempts={self.max_attempts})"

    def run(self, fn: Callable, data: Any = None) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)``. No sleeping is performed.
        """
        if not callable(fn):
            raise TypeError("fn must be callable")

        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue  # retry until attempts are exhausted
        return False, attempts


class JobQueue:
    """Orchestrates :class:`Job` objects using a composed :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self.jobs: Dict[str, Job] = {}
        self.order: List[str] = []          # insertion order -> FIFO tie-break
        self.completed: Dict[str, Job] = {} # finished jobs, kept for inspection
        self.failed: Dict[str, Job] = {}    # jobs that exhausted their retries

    # ------------------------------------------------------------------ queue
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data or {}, priority=priority)
        if job_id in self.jobs:
            existing = self.jobs[job_id]
            existing.data = job.data
            existing.priority = job.priority
            return
        self.jobs[job_id] = job
        self.order.append(job_id)

    def _pending_jobs(self) -> List[Job]:
        return [self.jobs[jid] for jid in self.order if jid in self.jobs]

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return ``(id, data)`` of the highest-priority pending job."""
        best: Optional[Job] = None
        best_key: Optional[Tuple[int, int]] = None
        for position, job_id in enumerate(self.order):
            job = self.jobs.get(job_id)
            if job is None:
                continue
            key = job.sort_key(position)
            if best_key is None or key < best_key:
                best_key = key
                best = job
        if best is None:
            return None
        self._remove(best.id)
        return best.id, best.data

    def _remove(self, job_id: str) -> None:
        self.jobs.pop(job_id, None)
        if job_id in self.order:
            self.order.remove(job_id)

    # -------------------------------------------------------------- execution
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` through the composed RetryPolicy."""
        job = self.jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data={})
            self.completed.setdefault(job_id, job)

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        self._remove(job_id)

        if success:
            self.completed[job_id] = job
        else:
            self.failed[job_id] = job
        return success

    # ------------------------------------------------------------ inspection
    def __len__(self) -> int:
        return len(self.jobs)

    @property
    def pending(self) -> List[Job]:
        return self._pending_jobs()

    def is_empty(self) -> bool:
        return not self.jobs

    def peek_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority pending job without removing it."""
        pending = sorted(
            enumerate(self._pending_jobs()),
            key=lambda pair: pair[1].sort_key(pair[0]),
        )
        if not pending:
            return None
        job = pending[0][1]
        return job.id, job.data