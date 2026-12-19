from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = "queued"          # queued | running | completed | failed
    result: Optional[dict] = None


class JobQueue:
    """Simple FIFO job queue with per-job result lookup."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler or self._default_handler
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        with self._lock:
            job_id = job_id or uuid.uuid4().hex
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job)
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "completed":
                return None
            return job.result

    def process_next(self) -> Optional[dict]:
        """Process the next FIFO job; returns its result if available."""
        with self._lock:
            if not self._pending:
                return None
            job = self._pending.popleft()
            job.status = "running"
            try:
                job.result = self._handler(dict(job.data))
                job.status = "completed"
            except Exception as exc:                      # noqa: BLE001
                job.result = {"error": str(exc)}
                job.status = "failed"
            return job.result

    def drain(self) -> Dict[str, Optional[dict]]:
        """Process all queued jobs and return {job_id: result}."""
        with self._lock:
            return {job.job_id: self.process_next() for _ in range(len(self._pending))}

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def __len__(self) -> int:
        return len(self._jobs)

    @property
    def pending_count(self) -> int:
        return len(self._pending)


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.drain()
    print(get_result := queue.get_result(job_id))