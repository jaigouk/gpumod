"""Composable job queue: Job (data), RetryPolicy (retry logic), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates 'call fn, retry on failure with bounded attempts'.

    No sleeping is performed; retries happen immediately.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
        return False, attempts


class JobQueue:
    """Priority queue of Jobs that delegates all retrying to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._pending: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = itertools.count()

    # -- construction ----------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._pending[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    # -- consumption -----------------------------------------------------

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._pending.pop(job_id, None)
            if job is None:
                continue  # stale or already processed entry
            return job.id, job.data
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        for _neg_priority, _seq, job_id in sorted(self._heap):
            job = self._pending.get(job_id)
            if job is not None:
                return job.id, job.data
        return None

    # -- execution -------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        if success:
            self._pending.pop(job_id, None)
        return success

    # -- introspection ---------------------------------------------------

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)


def _exercise() -> None:
    queue = JobQueue(RetryPolicy(max_attempts=3))
    queue.add_job("b", {"n": 1}, priority=1)
    queue.add_job("a", {"n": 2}, priority=5)
    queue.add_job("c", {"n": 3}, priority=1)

    calls: dict[str, int] = {}

    def flaky(data: dict) -> Any:
        job_id = data.get("id")
        calls[job_id] = calls.get(job_id, 0) + 1
        if calls[job_id] < 2:
            raise RuntimeError("boom")
        return data

    queue.process_job("b", lambda data: flaky({**data, "id": "b"}))

    for job_id in ("a", "b", "c"):
        data = queue.get_job(job_id).data
        queue.process_job(job_id, lambda d: flaky({**d, "id": queue.get_job(job_id).id}))


if __name__ == "__main__":
    _exercise()