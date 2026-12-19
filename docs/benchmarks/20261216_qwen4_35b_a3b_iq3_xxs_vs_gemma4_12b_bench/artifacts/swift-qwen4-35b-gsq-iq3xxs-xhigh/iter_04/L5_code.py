"""Composable job queue: Job (data) + RetryPolicy (retries) + JobQueue (orchestration)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry a callable until it succeeds or max_attempts is reached. Never sleeps."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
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
    """Priority queue (FIFO within equal priority) driven by a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._pending: List[Job] = []
        self._jobs: Dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=int(priority))
        self._jobs[job_id] = job
        self._pending.append(job)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._pending:
            return None
        best_index = 0
        best = self._pending[0]
        for i in range(1, len(self._pending)):
            if self._pending[i].priority > best.priority:
                best_index, best = i, self._pending[i]
        job = self._pending.pop(best_index)
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        self._pending = [j for j in self._pending if j is not job]
        return success