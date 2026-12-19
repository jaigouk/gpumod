from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"

JobHandler = Callable[[dict], dict]


@dataclass
class Job:
    job_id: str
    data: dict = field(default_factory=dict)
    status: str = PENDING
    result: Optional[dict] = None
    error: Optional[str] = None


def _default_handler(data: dict) -> dict:
    """Trivial handler: echoes the payload back with a status key."""
    return {"status": "ok", "data": dict(data)}


class JobQueue:
    """A basic FIFO job queue.

    Jobs are stored in insertion order and processed first-in-first-out.
    """

    def __init__(self, handler: Optional[JobHandler] = None) -> None:
        self._pending: deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._handler: JobHandler = handler or _default_handler

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data), status=PENDING)
            self._jobs[job_id] = job
            self._pending.append(job)
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != COMPLETED or job.result is None:
                return None
            return dict(job.result)

    def get_status(self, job_id: str) -> Optional[str]:
        """Return the current status of a job, or None if unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job is not None else None

    def process_next(self, handler: Optional[JobHandler] = None) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job = self._pending.popleft()

        handler = handler or self._handler
        job.status = RUNNING
        try:
            job.result = dict(handler(job.data))
            job.status = COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = FAILED
        return job.job_id

    def process_all(self, handler: Optional[JobHandler] = None) -> int:
        """Process every pending job in FIFO order. Returns jobs processed."""
        processed = 0
        while True:
            job_id = self.process_next(handler)
            if job_id is None:
                break
            processed += 1
        return processed

    def run(self, handler: Optional[JobHandler] = None, poll: float = 0.05,
            max_iterations: Optional[int] = None) -> None:
        """Drain the queue, polling for new jobs between iterations."""
        iterations = 0
        while self._pending or iterations == 0:
            self.process_next(handler)
            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break
            if self._pending:
                continue
            time.sleep(poll)

    def wait(self, job_id: str, timeout: Optional[float] = None,
             poll: float = 0.05) -> Optional[dict]:
        """Block until the job completes or the timeout elapses."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            result = self.get_result(job_id)
            if result is not None:
                return result
            status = self.get_status(job_id)
            if status in (FAILED, None):
                return None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(poll)

    # ------------------------------------------------------------------ #
    # Introspection helpers
    # ------------------------------------------------------------------ #
    def pending_ids(self) -> list[str]:
        with self._lock:
            return [job.job_id for job in self._pending]

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue total={len(self._jobs)} pending={len(self._pending)}>"