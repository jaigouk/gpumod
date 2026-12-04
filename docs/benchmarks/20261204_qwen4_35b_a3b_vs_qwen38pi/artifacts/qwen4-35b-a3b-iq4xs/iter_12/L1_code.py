from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


class JobStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None


class JobQueue:
    """A simple in-memory FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._queue: deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler or self._default_handler
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job. Returns the job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=data if isinstance(data, dict) else dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.result

    # ---------------------------------------------------------- Processing

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = JobStatus.PROCESSING

        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = str(exc)
            return job.job_id

        with self._lock:
            job.status = JobStatus.COMPLETED
            job.result = result if isinstance(result, dict) else {"result": result}
        return job.job_id

    def process_all(self) -> int:
        """Drain the queue. Returns the number of jobs processed."""
        count = 0
        while self._queue:
            self.process_next()
            count += 1
        return count

    # ------------------------------------------------------------- Introspection

    def status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        return self.size

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    # -------------------------------------------------------------- Internals

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "echo": data}

    def __repr__(self) -> str:  # pragma: no cover
        with self._lock:
            return f"<JobQueue pending={len(self._queue)} total={len(self._jobs)}>"


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.process_all()

    print(queue.get_result(job_id))  # {'status': 'completed', 'echo': {...}}
    print(queue.get_result("job2"))
    print(queue.get_result("missing"))  # None