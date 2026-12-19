"""A composable job queue: Job, RetryPolicy, JobQueue."""

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class Job:
    """A unit of work with a priority and a retry counter."""

    id: str
    data: Dict[str, Any]
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Runs a callable, retrying on any exception up to `max_attempts` times."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call `fn(data)`, retrying until success or attempts exhausted.

        Returns (success, attempts_made). Never sleeps.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue of jobs, processed through an injected RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._heap: list = []
        self._counter = 0
        self._jobs: Dict[str, Job] = {}

    def add_job(self, job_id: str, data: Dict[str, Any], priority: int = 0) -> None:
        """Enqueue a job; later duplicates of `job_id` are ignored."""
        if job_id in self._jobs:
            return
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._counter += 1
        # Negate priority so higher priority sorts first; counter keeps FIFO ties.
        heapq.heappush(self._heap, (-priority, self._counter, job_id))

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Pop the highest-priority job (FIFO within a priority)."""
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` on the job's data via RetryPolicy."""
        job = self._jobs.pop(job_id, None)
        if job is None:
            raise KeyError(f"no such job: {job_id!r}")
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        return success

    def __len__(self) -> int:
        return len(self._jobs)