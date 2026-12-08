from dataclasses import dataclass
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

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
    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs = {}
        self._queue = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        existing = self._jobs.get(job_id)

        if existing is not None:
            existing.data = data
            existing.priority = priority
            return

        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._queue.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)

        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)

        if success:
            job.retries = 0
            self._remove_job(job_id)
        else:
            job.retries += attempts

        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        best_index = None
        best_key = None

        for index, job_id in enumerate(self._queue):
            job = self._jobs.get(job_id)

            if job is None:
                continue

            key = (-job.priority, index)

            if best_key is None or key < best_key:
                best_key = key
                best_index = index

        if best_index is None:
            return None

        job_id = self._queue[best_index]
        job = self._jobs[job_id]
        return job_id, job.data

    def _remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

        try:
            self._queue.remove(job_id)
        except ValueError:
            pass