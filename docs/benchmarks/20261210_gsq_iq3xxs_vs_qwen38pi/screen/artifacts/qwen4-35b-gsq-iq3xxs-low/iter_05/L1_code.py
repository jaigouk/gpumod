"""A basic in-memory FIFO job queue."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional


PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETED = "COMPLETED"
FAILED = "FAILED"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobQueue:
    """
    FIFO job queue.

    Jobs are stored internally in insertion order and can be run either
    manually (`run_next` / `run_all`) or automatically by a background
    worker thread (`start` / `stop`).
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None,
                 autostart: bool = False, poll_interval: float = 0.01) -> None:
        self._jobs: "OrderedDictLike[str, Job]" = {}          # insertion order preserved
        self._pending: deque[str] = deque()                   # FIFO order
        self._lock = threading.RLock()
        self._work_available = threading.Event()
        self._closed = threading.Event()

        self._handler = handler or self._default_handler
        self._thread: Optional[threading.Thread] = None
        self._poll_interval = poll_interval
        self._stop_requested = False

        if autostart:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)

        self._work_available.set()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job, or None if unavailable."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.status != COMPLETED:
            return None
        return job.result

    def status(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
        return job.status if job else "UNKNOWN"

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        return job is not None and job.status in (COMPLETED, FAILED)

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Block until `job_id` finishes; return its result (None if failed)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_done(job_id):
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(self._poll_interval)
        return self.get_result(job_id)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def run_next(self) -> Optional[str]:
        """Process the oldest pending job; returns its job_id or None."""
        with self._lock:
            while self._pending:
                job_id = self._pending.popleft()
                job = self._jobs[job_id]
                break
            else:
                return None
            job.status = RUNNING

        try:
            result = self._handler(dict(job.data))
            job.result = dict(result) if isinstance(result, dict) else {"value": result}
            job.status = COMPLETED
        except Exception as exc:                     # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = FAILED
        finally:
            job.finished_at = time.time()

        if not self._pending:
            self._work_available.clear()
        return job_id

    def run_all(self) -> None:
        """Process every pending job (blocking)."""
        while self.run_next() is not None:
            pass

    def start(self) -> "JobQueue":
        """Start the background worker thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_requested = False
            self._closed.clear()
            self._thread = threading.Thread(
                target=self._worker, name="job-queue-worker", daemon=True
            )
            self._thread.start()
        return self

    def stop(self, wait: bool = True) -> None:
        """Stop the background worker thread."""
        self._stop_requested = True
        self._work_available.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and wait:
            thread.join(timeout=5)
        self._closed.set()

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _worker(self) -> None:
        while not self._stop_requested:
            self.run_next()
            self._work_available.wait(self._poll_interval)
            self._work_available.clear()
        self.run_all()  # drain anything still queued on shutdown
        self._closed.set()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": data}

    @staticmethod
    def new_job_id() -> str:
        """Generate a unique job_id."""
        return uuid.uuid4().hex