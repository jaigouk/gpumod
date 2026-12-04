"""A minimal in-process, thread-safe FIFO job queue."""

from __future__ import annotations

import threading
import traceback
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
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
    """
    FIFO job queue.

    Jobs are stored internally in insertion order and processed by a
    background worker thread (or manually via `process_pending`).
    """

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        autostart: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler or self._default_handler
        self._closed = False
        self._worker: Optional[threading.Thread] = None

        if autostart:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the back of the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._condition:
            if self._closed:
                raise RuntimeError("JobQueue is closed")
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")

            self._jobs[job_id] = Job(job_id=job_id, data=data)
            self._pending.append(job_id)
            self._condition.notify()
            return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return job.result

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def wait_for_result(
        self, job_id: str, timeout: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        """Block until the job finishes; returns its result or None on failure."""
        with self._condition:
            if job_id not in self._jobs:
                return None
            self._condition.wait_for(
                lambda: self._jobs[job_id].status
                in (JobStatus.COMPLETED, JobStatus.FAILED),
                timeout=timeout,
            )
            job = self._jobs[job_id]
            return job.result if job.status is JobStatus.COMPLETED else None

    def process_pending(self) -> int:
        """
        Process all currently queued jobs synchronously.
        Returns the number of jobs processed.
        """
        count = 0
        while True:
            job = self._next_job()
            if job is None:
                return count
            self._execute(job)
            count += 1

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def size(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------------------ #
    # Worker / lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._closed = False
            self._worker = threading.Thread(
                target=self._run, name="JobQueueWorker", daemon=True
            )
            self._worker.start()

    def close(self, wait: bool = True) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        worker = self._worker
        if wait and worker is not None and worker.is_alive():
            worker.join()
        with self._lock:
            self._worker = None

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "echo": data}

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if self._closed and not self._pending:
                    return
                job = self._execute_locked_next()
            if job is not None:
                self._execute(job)

    def _execute_locked_next(self) -> Optional[Job]:
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job.status = JobStatus.RUNNING
        return job

    def _next_job(self) -> Optional[Job]:
        with self._lock:
            if not self._pending:
                return None
            return self._execute_locked_next()

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job.data)
        except Exception:  # noqa: BLE001
            with self._condition:
                job.status = JobStatus.FAILED
                job.error = traceback.format_exc()
                job.result = None
                self._condition.notify_all()
            return

        if not isinstance(result, dict):
            result = {"value": result}

        with self._condition:
            job.status = JobStatus.COMPLETED
            job.result = result
            self._condition.notify_all()