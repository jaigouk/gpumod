"""Basic in-memory FIFO job queue."""

from __future__ import annotations

import queue
import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    order: int = 0
    error: Optional[str] = None


def default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
    """Minimal default job handler: echo the input data back."""
    return {"job_data": data, "status": "ok"}


class JobQueue:
    """A simple FIFO job queue.

    Jobs are stored internally, processed in the order they were added,
    and results are retrievable by job_id.
    """

    def __init__(self, handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None):
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []           # FIFO tracking
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._counter: int = 0
        self._lock = threading.Lock()
        self._handler = handler or default_handler

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"job_id already exists: {job_id}")
            self._counter += 1
            self._jobs[job_id] = Job(job_id=job_id, data=data, order=self._counter)
            self._order.append(job_id)
            self._queue.put(job_id)
        return job_id

    def next_job_id(self) -> Optional[str]:
        """Remove and return the next job_id in FIFO order (None if empty)."""
        try:
            job_id = self._queue.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return self.next_job_id()
            job.status = JobStatus.RUNNING
        return job_id

    def process_next(self) -> Optional[str]:
        """Process the next queued job; returns the job_id or None if empty."""
        job_id = self.next_job_id()
        if job_id is None:
            return None
        job = self._jobs[job_id]
        try:
            job.result = self._handler(job.data)
            job.status = JobStatus.DONE
        except Exception as exc:                     # noqa: BLE001
            job.status = JobStatus.FAILED
            job.error = str(exc)
        return job_id

    def process_all(self) -> None:
        """Process every queued job until the queue is empty."""
        while self.process_next() is not None:
            pass

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job (None if unknown or unfinished)."""
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.DONE:
            return None
        return job.result

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def __len__(self) -> int:
        return self._queue.qsize()

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs