from dataclasses import dataclass
from typing import Callable, Tuple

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
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.job_order = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = new_job
        self.job_order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self):
        if not self.job_order:
            return None
        max_prio = -float('inf')
        selected_id = None
        for jid in self.job_order:
            job = self.jobs[jid]
            if job.priority > max_prio:
                max_prio = job.priority
                selected_id = jid
        selected_job = self.jobs[selected_id]
        return (selected_job.id, selected_job.data)