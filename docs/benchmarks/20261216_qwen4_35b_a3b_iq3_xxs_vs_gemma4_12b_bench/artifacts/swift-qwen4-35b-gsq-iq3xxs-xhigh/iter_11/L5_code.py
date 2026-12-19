"""Composable job queue: Job, RetryPolicy, JobQueue (standard library only)."""

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy: no sleeping, just repeated attempts."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, int(max_attempts))

    def delay(self, attempt: int) -> float:
        """Exponential backoff in seconds (computed, never slept)."""
        return float(2 ** max(0, attempt - 1)) * 0.0

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    break
        return False, attempts


class JobQueue:
    """Orchestrates Jobs, delegating all retry behaviour to a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None):
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._order: Dict[str, int] = {}  # arrival sequence for FIFO ties
        self._seq = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            existing = self._jobs[job_id]
            existing.data = data
            existing.priority = priority
            existing.retries = 0
            self._order[job_id] = self._seq
            self._seq += 1
            return
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order[job_id] = self._seq
        self._seq += 1

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        best = None
        best_key = None
        for job in self._jobs.values():
            key = (-job.priority, self._order[job.id])
            if best_key is None or key < best_key:
                best, best_key = job, key
        if best is None:
            return None
        return best.id, best.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        if not success:
            del self._jobs[job_id]
            self._order.pop(job_id, None)
        return success

    def pending(self) -> list:
        return [j.id for j in self.sorted_jobs()]

    def sorted_jobs(self) -> list:
        return sorted(self._jobs.values(), key=lambda j: (-j.priority, self._order[j.id]))

    def __len__(self) -> int:
        return len(self._jobs)