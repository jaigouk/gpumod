"""Composable job queue: Job (data) + RetryPolicy (retries) + JobQueue (orchestration)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff strategy (no real sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of Jobs, processed through a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._order: Dict[str, int] = {}
        self._seq = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order[job_id] = self._seq
        self._seq += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        pending = self._pending()
        if not pending:
            return None
        job = pending[0]
        del self._jobs[job.id]
        del self._order[job.id]
        return job.id, job.data

    def _pending(self) -> List[Job]:
        return sorted(
            self._jobs.values(), key=lambda j: (-j.priority, self._order[j.id])
        )

    def __len__(self) -> int:
        return len(self._jobs)

    def __repr__(self) -> str:
        return f"JobQueue(pending={len(self._jobs)}, policy={self.policy!r})"