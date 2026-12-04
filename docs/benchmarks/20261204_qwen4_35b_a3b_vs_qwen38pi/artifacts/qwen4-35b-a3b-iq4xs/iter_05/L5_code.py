"""A small, composable job queue with retry-with-backoff support.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    """A unit of work held by :class:`JobQueue`."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0
    completed: bool = field(default=False)


class RetryPolicy:
    """Retry-with-backoff policy.

    Composable: any callable ``fn`` taking a single argument can be run
    through :meth:`run`. No sleeping is performed; :meth:`backoff_delay`
    only reports the delay that *would* be used.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def backoff_delay(self, attempt: int) -> float:
        """Exponential backoff for a 1-based attempt number (seconds)."""
        return float(min(2 ** max(0, int(attempt) - 1), 30.0))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
                # Would sleep here: time.sleep(self.backoff_delay(attempts))
                continue
        return False, attempts


class JobQueue:
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._pending: set[str] = set()
        self._counter = itertools.count()

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
            job.completed = False
        if job_id not in self._pending:
            heapq.heappush(self._heap, (-int(priority), next(self._counter), job_id))
            self._pending.add(job_id)

    def __len__(self) -> int:
        self._collect_done()
        return len(self._pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._pending

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def _collect_done(self) -> None:
        """Drop heap entries whose jobs are no longer pending."""
        while self._heap and self._heap[0][2] not in self._pending:
            heapq.heappop(self._heap)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return ``(id, data)`` of the highest-priority pending job.

        Ties are broken FIFO. The job is left in the queue.
        """
        self._collect_done()
        if not self._heap:
            return None
        _, _, job_id = self._heap[0]
        job = self._jobs.get(job_id)
        if job is None or job.completed:
            return None
        return job.id, job.data

    # -------------------------------------------------------------- execution

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job's data, honouring the retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            job.completed = True
            self._pending.discard(job_id)
        return success

    def process_all(self, processor: Callable) -> Dict[str, bool]:
        """Process every pending job, highest priority first."""
        results: Dict[str, bool] = {}
        while True:
            nxt = self.get_next_job()
            if nxt is None:
                break
            job_id, _ = nxt
            results[job_id] = self.process_job(job_id, processor)
        return results