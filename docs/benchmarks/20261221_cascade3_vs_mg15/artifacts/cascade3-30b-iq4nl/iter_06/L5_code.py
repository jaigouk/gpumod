from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts_made = 0
        for _ in range(self.max_attempts):
            attempts_made += 1
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made


class JobQueue:
    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._order:
            return None
        best_idx = 0
        best_priority = self._jobs[self._order[0]].priority
        for i in range(1, len(self._order)):
            current_priority = self._jobs[self._order[i]].priority
            if current_priority > best_priority:
                best_priority = current_priority
                best_idx = i
        best_id = self._order.pop(best_idx)
        return best_id, self._jobs[best_id].data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, _ = self._retry_policy.run(processor, job.data)
        del self._jobs[job_id]
        if job_id in self._order:
            self._order.remove(job_id)
        return success