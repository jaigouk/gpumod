from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Runs a callable, retrying on failure with a fixed attempt budget (no sleeping)."""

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
                continue
        return False, attempts


class JobQueue:
    """Priority queue of Jobs, executed through a composed RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def get_next_job(self) -> Tuple[str, dict] | None:
        job = self._best()
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        index = self._index_of(job_id)
        if index is None:
            raise KeyError(job_id)
        job = self._jobs.pop(index)
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts - 1
        return success

    def _best(self) -> Job | None:
        best: Job | None = None
        for job in self._jobs:  # insertion order preserves FIFO tie-breaking
            if best is None or job.priority > best.priority:
                best = job
        return best

    def _index_of(self, job_id: str) -> int | None:
        for index, job in enumerate(self._jobs):
            if job.id == job_id:
                return index
        return None