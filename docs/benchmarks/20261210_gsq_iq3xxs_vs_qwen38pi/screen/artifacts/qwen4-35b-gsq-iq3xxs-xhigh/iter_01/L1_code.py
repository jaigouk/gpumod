from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    """A minimal FIFO job queue.

    Jobs are stored internally in the order they were added and are
    processed in that same order.
    """

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        max_size: Optional[int] = None,
    ) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._handler = handler or self._default_handler
        self._max_size = max_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if self._max_size is not None and len(self._jobs) >= self._max_size:
                raise OverflowError(f"queue is full (max_size={self._max_size})")

            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
        return job_id

    def get_result(self, job_id: str) -> Dict[str, Any] | None:
        """Return the result of a completed job, or None if not available."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    def process_next(self) -> Optional[Job]:
        """Process and return the next job (FIFO), or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = JobStatus.PROCESSING

        try:
            job.result = self._handler(job.data)
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED

        return job

    def process_all(self) -> Dict[str, Job]:
        """Process every pending job in FIFO order. Returns all jobs."""
        while self.process_next() is not None:
            pass
        return dict(self._jobs)

    def get_status(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def peek(self) -> Optional[str]:
        """Return the job_id of the next job to be processed."""
        with self._lock:
            return self._queue[0].job_id if self._queue else None

    # ------------------------------------------------------------------
    # Dunders / helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "data": data}

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue pending={len(self._queue)} total={len(self._jobs)}>"


if __name__ == "__main__":
    queue = JobQueue()

    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email", "to": "a@example.com"})

    print(queue.peek())      # job1  (FIFO)
    print(queue.get_result("job1"))  # None - not processed yet

    queue.process_all()

    print(queue.get_result("job1"))
    print(queue.get_result("job2"))
    print(queue.get_status("job1"))
    print(queue)