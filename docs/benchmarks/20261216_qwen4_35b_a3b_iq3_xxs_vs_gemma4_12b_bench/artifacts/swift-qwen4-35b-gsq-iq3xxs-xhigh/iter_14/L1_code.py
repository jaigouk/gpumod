from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = "pending"          # pending | running | completed | failed
    result: Optional[dict] = None
    error: Optional[str] = None


class JobQueue:
    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._handler = handler or (lambda data: {"status": "completed", "echo": data})
        self._pending: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "completed":
                return None
            return dict(job.result or {})

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job; returns its job_id or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job = self._pending.popleft()
            job.status = "running"
        try:
            result = self._handler(job.data)
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.error = repr(exc)
        else:
            with self._lock:
                job.status = "completed"
                job.result = dict(result) if isinstance(result, dict) else {"result": result}
        return job.job_id

    def process_pending(self) -> int:
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)


if __name__ == "__main__":
    queue = JobQueue(handler=lambda d: {"processed": d["task"]})
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.process_pending()
    print(queue.get_result("job1"))
    print(queue.get_result("job2"))