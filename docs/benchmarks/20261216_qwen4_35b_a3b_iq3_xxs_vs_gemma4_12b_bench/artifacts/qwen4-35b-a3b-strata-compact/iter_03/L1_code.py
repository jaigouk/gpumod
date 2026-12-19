from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional


class JobStatus:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None


class JobQueue:
    """A minimal FIFO job queue with optional background processing."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        background: bool = True,
        poll_interval: float = 0.01,
    ) -> None:
        self._queue: deque[Job] = deque()          # FIFO storage
        self._jobs: dict[str, Job] = {}            # job_id -> Job
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._poll_interval = poll_interval
        self._stopped = threading.Event()
        self._worker: Optional[threading.Thread] = None

        if background:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job. Returns the job_id (identical to the one supplied)."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._queue.append(job)
            self._jobs[job_id] = job
            self._cv.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.COMPLETED:
                return None
            return dict(job.result)

    def status(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def wait_for(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until the job completes (or times out), then return its result."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    return dict(job.result) if job.result else None
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                self._cv.wait(0.05)

    def process_next(self) -> Optional[Job]:
        """Pop the oldest job and process it. Returns the job or None if empty."""
        with self._lock:
            job = self._queue.popleft() if self._queue else None
            if job is None:
                return None
            job.status = JobStatus.RUNNING

        try:
            job.result = self._handler(dict(job.data))
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # handler failure must not kill the queue
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED
        finally:
            job.finished_at = time.monotonic()
            with self._lock:
                self._cv.notify_all()
        return job

    def process_all(self) -> int:
        """Drain the queue. Returns the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def start(self) -> None:
        """Start (or restart) the background worker thread."""
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._stopped.clear()
            self._worker = threading.Thread(
                target=self._run, name="jobqueue-worker", daemon=True
            )
            self._worker.start()

    def stop(self, timeout: float | None = None) -> None:
        """Signal the worker to stop and wait for it to exit."""
        self._stopped.set()
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def __len__(self) -> int:
        return len(self._queue)

    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ---------------------------------------------------------- internals

    def _run(self) -> None:
        while not self._stopped.is_set():
            job = self.process_next()
            if job is None:
                with self._lock:
                    self._cv.wait(self._poll_interval)

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {
            "echo": dict(data),
            "keys": sorted(data),
            "processed_at": time.time(),
        }