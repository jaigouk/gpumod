from dataclasses import dataclass
from typing import Callable, Any

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable[[dict], Any], data: dict) -> tuple[bool, int]:
        attempts_made = 0
        while attempts_made < self.max_attempts:
            try:
                fn(data)
                return True, attempts_made + 1
            except Exception:
                attempts_made += 1
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.pending: list[str] = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = job
        self.pending.append(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.pending:
            return None

        max_p = -1
        best_id = None

        for jid in self.pending:
            p = self.jobs[jid].priority
            if p > max_p:
                max_p = p
                best_id = jid

        if best_id is not None:
            self.pending.remove(best_id)
            return (best_id, self.jobs[best_id].data)
        return None

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts

        if success:
            if job_id in self.pending:
                self.pending.remove(job_id)
            if job_id in self.jobs:
                del self.jobs[job_id]

        return success