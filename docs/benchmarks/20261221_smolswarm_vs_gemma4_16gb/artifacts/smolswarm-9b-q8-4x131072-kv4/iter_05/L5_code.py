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
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts < self.max_attempts:
                    # Optional: backoff could be added here, per instructions — no sleep
                    continue
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._processed_jobs: set[str] = set()
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if priority < 0:
            raise ValueError("Priority must be non-negative")
        job = Job(id=job_id, data=data, priority=priority, retries=0)
        self._jobs.append(job)
        # Simple sort by (-priority, insertion order) to keep FIFO within same priority
        self._jobs.sort(key=lambda j: (-j.priority, self._jobs.index(j)))

    def _is_retryable(self, job_id: str) -> bool:
        return job_id not in self._processed_jobs

    def _should_skip(self, job: Job) -> bool:
        # Skip if max retries exceeded
        return job.retries >= self._retry_policy.max_attempts

    def _mark_processed(self, job: Job) -> None:
        self._processed_jobs.add(job.id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._get_job(job_id)
        if job is None:
            return False

        retries = job.retries + 1
        success, attempts = self._retry_policy.run(processor, job.data)

        if success:
            job.retries = attempts
            self._mark_processed(job)
            self._remove_job(job_id)
            return True
        else:
            job.retries = attempts
            self._requeue_job(job, attempts)
            return False

    def _get_job(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def _remove_job(self, job_id: str) -> None:
        self._jobs = [j for j in self._jobs if j.id != job_id]

    def _requeue_job(self, job: Job, attempts: int) -> None:
        self._remove_job(job.id)
        job.retries = attempts
        self._jobs.append(job)
        # Re-sort
        self._jobs.sort(key=lambda j: (-j.priority, self._jobs.index(j)))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._jobs:
            return None
        job = self._jobs[0]
        return job.id, job.data