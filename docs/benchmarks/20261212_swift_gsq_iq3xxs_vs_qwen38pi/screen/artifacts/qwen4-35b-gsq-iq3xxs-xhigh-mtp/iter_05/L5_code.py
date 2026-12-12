"""A small, composable job queue.

Components:
    * ``Job``         -- a plain data holder for a unit of work.
    * ``RetryPolicy`` -- retry-with-backoff execution strategy (no sleeping).
    * ``JobQueue``    -- priority queue that delegates execution to a policy.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Execute a callable, retrying on any exception.

    ``run`` never sleeps; the exponential backoff schedule is only computed
    (see ``backoff_delay``) so it can be inspected or overridden.
    """

    def __init__(self, max_attempts: int = 4, base_delay: float = 0.0) -> None:
        self.max_attempts = int(max_attempts)
        self.base_delay = float(base_delay)

    def backoff_delay(self, attempt: int) -> float:
        """Exponential backoff for the *next* attempt (no sleeping happens)."""
        if attempt < 1:
            return 0.0
        return self.base_delay * (2 ** (attempt - 1))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying until success or attempts exhausted."""
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of :class:`Job` objects executed through a :class:`RetryPolicy`."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy: RetryPolicy = policy if policy is not None else RetryPolicy()
        self._by_id: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, Job]] = []  # (-priority, seq, job)
        self._seq: int = 0

    # ------------------------------------------------------------------ jobs
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=int(priority))
        self._by_id[job_id] = job
        heapq.heappush(self._heap, (-job.priority, self._seq, job))
        self._seq += 1

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._by_id.get(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority pending job (FIFO within priority)."""
        if not self._heap:
            return None
        _, _, job = heapq.heappop(self._heap)
        return job.id, job.data

    # ----------------------------------------------------------- processing
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job's data via the composed retry policy."""
        job = self._by_id.get(job_id)
        if job is None:
            return False

        success, attempts = self.policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)

        if success:
            self._drop(job)
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Convenience: take the next job and process it."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        return self.process_job(nxt[0], processor)

    # --------------------------------------------------------------- helpers
    def _drop(self, job: Job) -> None:
        self._heap = [entry for entry in self._heap if entry[2] is not job]
        heapq.heapify(self._heap)

    @property
    def jobs(self) -> Dict[str, Job]:
        return dict(self._by_id)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[Job]:
        for entry in sorted(self._heap):
            yield entry[2]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(pending={len(self._heap)}, policy={self.policy!r})"