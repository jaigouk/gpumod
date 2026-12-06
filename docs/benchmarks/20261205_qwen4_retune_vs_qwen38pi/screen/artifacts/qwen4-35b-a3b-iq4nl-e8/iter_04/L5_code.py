"""Composable job queue: Job, RetryPolicy, JobQueue."""

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    """A single unit of work held by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. Retries are counted, never slept on."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def backoff_for(self, attempt: int) -> float:
        """Exponential backoff delay (seconds) for a given 1-based attempt."""
        return float(2 ** (attempt - 1))

    def run(self, fn: Callable, data) -> tuple:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    return (False, attempts)
                continue
            return (True, attempts)
        return (False, attempts)


class JobQueue:
    """FIFO-by-priority queue that delegates execution to a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: dict[str, list[Job]] = {}
        self._order: int = 0
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add (or replace) a job in the queue."""
        job = Job(id=job_id, data=data, priority=priority)
        self._order += 1
        bucket = self._jobs.setdefault(job_id, [])
        bucket[:] = [existing for existing in bucket if existing.id != job_id]
        self._index[job_id] = self._order
        bucket.append(job)

    _index: dict = field(default_factory=dict)  # type: ignore[assignment]

    def _pop_next(self) -> Job | None:
        best: Job | None = None
        for bucket in self._jobs.values():
            for job in bucket:
                if best is None:
                    best = job
                    continue
                if (job.priority, -self._index[job.id]) > (best.priority, -self._index[best.id]):
                    best = job
        if best is None:
            return None
        self._jobs[best.id] = [j for j in self._jobs[best.id] if j.id != best.id]
        if not self._jobs[best.id]:
            self._jobs.pop(best.id, None)
        return best

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job's data under the retry policy."""
        job = self._find(job_id)
        if job is None:
            return False
        self._remove(job)
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if attempts else 0
        return success

    def get_next_job(self) -> tuple | None:
        """Return ``(id, data)`` for the highest-priority job, or ``None``."""
        job = self._pop_next()
        if job is None:
            return None
        return (job.id, job.data)

    def _find(self, job_id: str) -> Job | None:
        for bucket in self._jobs.values():
            for job in bucket:
                if job.id == job_id:
                    return job
        return None

    def _remove(self, job: Job) -> None:
        self._jobs[job.id] = [j for j in self._jobs.get(job.id, []) if j.id != job.id]
        if not self._jobs[job.id]:
            self._jobs.pop(job.id, None)

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._jobs.values())