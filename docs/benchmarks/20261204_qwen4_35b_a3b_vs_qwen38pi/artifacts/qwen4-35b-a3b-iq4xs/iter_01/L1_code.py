"""A minimal FIFO job queue with background processing."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    state: JobState = JobState.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


def _default_handler(job_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Default no-op handler: echoes the payload back as the result."""
    return {
        "job_id": job_id,
        "status": "completed",
        "data": data,
        "processed_at": time.time(),
    }


class JobQueue:
    """Thread-safe FIFO job queue processed by a single worker thread."""

    def __init__(
        self,
        handler: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
        poll_timeout: float = 0.05,
        autostart: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._work = threading.Condition(self._lock)
        self._pending: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler or _default_handler
        self._poll_timeout = poll_timeout
        self._running = False
        self._active = 0
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self.start()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._work:
            if self._worker is not None and self._worker.is_alive():
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._process_loop, name="job-queue-worker", daemon=True
            )
            self._worker.start()

    def close(self, wait: bool = True, timeout: Optional[float] = None) -> None:
        with self._work:
            self._running = False
            self._work.notify_all()
        worker = self._worker
        if worker is not None and wait and worker is not threading.current_thread():
            worker.join(timeout)
        with self._lock:
            self._worker = None

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job; returns the job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._work:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job)          # FIFO
            self._work.notify_all()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, otherwise None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state is not JobState.COMPLETED:
                return None
            return dict(job.result or {})

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return job is not None and job.state in (JobState.COMPLETED, JobState.FAILED)

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> dict | None:
        """Block until the job finishes; returns its result or None."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._work:
            while True:
                job = self._jobs.get(job_id)
                if job is None or job.state in (JobState.COMPLETED, JobState.FAILED):
                    return dict(job.result) if job and job.state is JobState.COMPLETED else None
                if deadline is None:
                    self._work.wait(self._poll_timeout)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._work.wait(min(remaining, self._poll_timeout))

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """Block until the queue is drained. Returns True if it drained in time."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._work:
            while self._pending or self._active:
                if deadline is None:
                    self._work.wait(self._poll_timeout)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._work.wait(min(remaining, self._poll_timeout))
            return True

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def size(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __len__(self) -> int:
        return self.size()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _process_loop(self) -> None:
        while True:
            job = self._next_job()
            if job is None:
                return
            self._execute(job)

    def _next_job(self) -> Optional[Job]:
        with self._work:
            while not self._pending and self._running:
                self._work.wait(self._poll_timeout)
            if not self._pending:
                return None
            job = self._pending.popleft()      # FIFO order
            job.state = JobState.RUNNING
            self._active += 1
            return job

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job.job_id, job.data)
            if not isinstance(result, dict):
                result = {"result": result}
            job.result = result
            job.error = None
            job.state = JobState.COMPLETED
        except Exception as exc:               # noqa: BLE001
            job.result = None
            job.error = f"{type(exc).__name__}: {exc}"
            job.state = JobState.FAILED
        finally:
            job.finished_at = time.time()
            with self._work:
                self._active -= 1
                self._work.notify_all()


if __name__ == "__main__":
    with JobQueue() as queue:
        queue.add_job("job1", {"task": "process_data"})
        queue.add_job("job2", {"task": "generate_report"})

        queue.wait_all(timeout=5.0)

        print(queue.get_result("job1"))
        print(queue.get_result("job2"))
        print(queue.get_result("missing"))