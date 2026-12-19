from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[Exception] = None


class JobQueue:
    """Simple FIFO job queue with thread-safe state tracking."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._queue: deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._handler = handler or (lambda data: {"status": "done", "echo": data})

    # --- API ---------------------------------------------------------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else None

    def get_status(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    # --- processing --------------------------------------------------

    def process_next(self) -> Optional[str]:
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = JobStatus.RUNNING
        try:
            result = self._handler(job.data)
        except Exception as exc:
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = exc
            return job.job_id
        with self._lock:
            job.status = JobStatus.COMPLETED
            job.result = dict(result) if isinstance(result, dict) else {"result": result}
        return job.job_id

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)