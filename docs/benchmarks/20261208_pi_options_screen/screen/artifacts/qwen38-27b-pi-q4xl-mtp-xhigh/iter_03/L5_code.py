from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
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
        self._jobs: Dict[str, Job] = {}
        self._pending: List[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority

        if job_id not in self._pending:
            self._pending.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries += max(0, attempts_made - 1)

        if job_id in self._pending:
            self._pending.remove(job_id)

        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._pending:
            return None

        best_index = 0
        best_job = self._jobs[self._pending[0]]

        for index in range(1, len(self._pending)):
            job = self._jobs[self._pending[index]]
            if job.priority > best_job.priority:
                best_job = job
                best_index = index

        job_id = self._pending.pop(best_index)
        return (job_id, self._jobs[job_id].data)