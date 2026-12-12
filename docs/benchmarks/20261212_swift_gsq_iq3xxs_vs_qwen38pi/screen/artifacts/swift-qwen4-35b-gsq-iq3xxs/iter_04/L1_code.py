from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def default_handler(data: dict) -> dict:
    """Default job handler: echoes the payload back as the result."""
    return {"status": "ok", "data": dict(data)}


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    """A minimal FIFO job queue with per-job result storage."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._handler: Callable[[dict], dict] = handler or default_handler
        self._jobs: Dict[str, Job] = {}
        self._queue: deque[str] = deque()          # FIFO of pending job_ids
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    # ------------------------------------------------------------------ #
    # Enqueue
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            job_id = uuid.uuid4().hex
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"job_id already exists: {job_id}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._queue.append(job_id)
            self._condition.notify_all()
        return job_id

    # ------------------------------------------------------------------ #
    # Results
    # ------------------------------------------------------------------ #
    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else Job(
                job_id=job.job_id, data=dict(job.data), status=job.status,
                result=None if job.result is None else dict(job.result),
                error=job.error,
            )

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return job is not None and job.status in (JobStatus.COMPLETED, JobStatus.FAILED)

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> dict | None:
        """Block until the job finishes; returns its result or None."""
        with self._condition:
            self._condition.wait_for(lambda: self.is_done(job_id), timeout)
            return self.get_result(job_id)

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def _next_pending(self) -> Optional[Job]:
        while self._queue:
            job = self._jobs.get(self._queue[0])
            if job is None:
                self._queue.popleft()
                continue
            if job.status is JobStatus.PENDING:
                return job
            self._queue.popleft()
        return None

    def process_next(self) -> tuple[str, dict | None]:
        """Run the next pending job in FIFO order; returns (job_id, result)."""
        with self._lock:
            job = self._next_pending()
            if job is None:
                raise IndexError("queue is empty")
            job_id = self._queue.popleft()
            job.status = JobStatus.RUNNING

        try:
            result = self._handler(job.data)
            if not isinstance(result, dict):
                result = {"value": result}
            with self._lock:
                job.status = JobStatus.COMPLETED
                job.result = result
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
            return job_id, None

        return job_id, dict(result)

    def process_all(self) -> Dict[str, dict]:
        """Process every pending job in FIFO order; returns {job_id: result}."""
        results: Dict[str, dict] = {}
        while True:
            with self._lock:
                if self._next_pending() is None:
                    return results
            job_id, result = self.process_next()
            if result is not None:
                results[job_id] = result

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def pending_ids(self) -> list[str]:
        with self._lock:
            return [job_id for job_id in self._queue
                    if self._jobs.get(job_id) is not None
                    and self._jobs[job_id].status is JobStatus.PENDING]

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending_ids())

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()
            self._queue.clear()

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue pending={len(self._queue)} total={len(self._jobs)}>"


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.process_all()
    print(len(queue))              # 0 pending
    print(queue.get_result("job1"))
    print(queue.get_result("job2"))
    print(queue.get_result("missing"))  # None