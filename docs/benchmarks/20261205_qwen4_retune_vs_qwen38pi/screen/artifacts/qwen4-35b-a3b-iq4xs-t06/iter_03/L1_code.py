"""A basic in-memory FIFO job queue."""

from __future__ import annotations

import threading
import uuid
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
    """FIFO job queue.

    Jobs are stored internally in insertion order and processed in that order.
    A handler callable may be supplied; it receives the job's data dict and
    must return a dict which becomes the job's result.
    """

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        autostart: bool = False,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._queue: Deque[str] = deque()
        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._running = False
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._queue.append(job_id)
            self._work_available.notify()
            return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job, or None if not available."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return job.result

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def process_all(self) -> None:
        """Process every queued job to completion (blocking)."""
        while True:
            job_id = self._next_job_id()
            if job_id is None:
                return
            self._execute(job_id)

    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------- worker thread

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._run, name="JobQueueWorker", daemon=True
            )
            self._worker.start()

    def stop(self, wait: bool = True) -> None:
        with self._lock:
            self._running = False
            self._work_available.notify_all()
        if wait and self._worker is not None:
            self._worker.join()
            self._worker = None

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def _run(self) -> None:
        while True:
            with self._lock:
                while self._running and not self._queue:
                    self._work_available.wait()
                if not self._running and not self._queue:
                    return
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
                job.status = JobStatus.RUNNING
            self._execute(job_id)

    # ------------------------------------------------------------ internals

    def _next_job_id(self) -> Optional[str]:
        with self._lock:
            if not self._queue:
                return None
            job_id = self._queue.popleft()
            job = self._jobs[job_id]
            job.status = JobStatus.RUNNING
            return job_id

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
        try:
            result = self._handler(dict(job.data))
            if not isinstance(result, dict):
                result = {"value": result}
            with self._lock:
                job.result = result
                job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
        finally:
            with self._lock:
                self._work_available.notify_all()

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "data": data}