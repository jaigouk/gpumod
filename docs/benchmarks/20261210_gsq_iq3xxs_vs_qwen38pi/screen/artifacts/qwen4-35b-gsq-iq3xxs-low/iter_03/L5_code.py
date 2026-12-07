"""A small, composable job queue built from Job, RetryPolicy, and JobQueue."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or max_attempts is reached."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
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
    """Orchestrates Jobs, delegating retry behaviour to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order.append(job_id)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Highest priority first; FIFO within equal priority. Removes the job."""
        if not self._order:
            return None
        best_index = 0
        for index in range(1, len(self._order)):
            candidate = self._jobs[self._order[index]]
            best = self._jobs[self._order[best_index]]
            if candidate.priority > best.priority:
                best_index = index
        job_id = self._order.pop(best_index)
        job = self._jobs[job_id]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        if job.retries < 0:
            job.retries = 0
        if not success and job_id in self._order:
            self._order.remove(job_id)
        return success

    def pending_ids(self) -> list[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs