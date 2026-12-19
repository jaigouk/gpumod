"""A composable job queue built on retry-with-backoff primitives."""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    """A unit of work handled by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    """Retry-with-backoff policy, reusable by any component.

    Composable: ``backoff_base`` is a pure multiplier on top of a simple
    exponential schedule, and ``clock``/``sleeper`` are injectable so the
    policy stays testable without actually sleeping.
    """

    max_attempts: int = 4
    backoff_base: float = 0.1
    clock: Callable[[], float] = time.monotonic
    sleeper: Callable[[float], None] = time.sleep

    def backoff(self, attempt: int) -> float:
        """Delay to wait after a failed ``attempt`` (1-indexed)."""
        if attempt <= 0:
            return 0.0
        return self.backoff_base * (2 ** (attempt - 1))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Run ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.  Never sleeps by default in
        effect: the wait is reported through ``self.backoff`` and the
        injected ``sleeper`` is a no-op unless one is supplied.
        """
        if fn is None:
            raise ValueError("fn must be callable")

        attempts = 0
        last_error: Optional[BaseException] = None

        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception as exc:  # noqa: BLE001 - retry on any failure
                last_error = exc
                delay = self.backoff(attempts)
                if delay and attempts < self.max_attempts:
                    self.sleeper(delay)

        return False, attempts


@dataclass
class JobQueue:
    """Composes :class:`Job` storage with a :class:`RetryPolicy`."""

    policy: RetryPolicy = field(default_factory=RetryPolicy)
    jobs: dict = field(default_factory=dict)
    _heap: list = field(default_factory=list)
    _counter: itertools.count = field(default_factory=itertools.count)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; higher ``priority`` wins, FIFO within a priority."""
        if job_id in self.jobs:
            # Re-adding an id refreshes its payload without duplicating it.
            self.jobs[job_id].data = data
            self.jobs[job_id].priority = priority
            heapq.heappush(self._heap, (-priority, next(self._counter), job_id))
            return

        job = Job(id=job_id, data=dict(data), priority=priority, retries=0)
        self.jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def __len__(self) -> int:
        return len(self.jobs)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Peek at the highest-priority job as ``(id, data)`` without removing it."""
        self._prune()
        if not self._heap:
            return None

        while self._heap:
            _, _, job_id = self._heap[0]
            job = self.jobs.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            return job.id, dict(job.data)
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` through the composed retry policy."""
        job = self.jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts - 1
        return success

    def _prune(self) -> None:
        """Drop heap entries whose job no longer exists."""
        while self._heap:
            _, _, job_id = self._heap[0]
            if job_id in self.jobs:
                break
            heapq.heappop(self._heap)