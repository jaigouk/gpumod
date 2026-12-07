"""Basic FIFO job queue."""

from __future__ import annotations

import threading
import time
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
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobQueue:
    """A simple in-memory FIFO job queue.

    Jobs are enqueued with `add_job` and processed by a worker
    (`process_next`, `run_pending` or the background thread started
    with `start`).  Results are retrievable with `get_result`.
    """

    def __init__(
        self,
        handler: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
        maxsize: Optional[int] = None,
    ) -> None:
        self._queue: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._running = False
        self._maxsize = maxsize
        self._handler = handler or self._default_handler

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Enqueue a job. Returns the job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if self._maxsize is not None and len(self._jobs) >= self._maxsize:
                raise RuntimeError("job queue is full")

            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job_id)
            self._work_available.notify()
            return job_id

    def add_job_auto(self, data: Dict[str, Any]) -> str:
        """Convenience: enqueue with a generated unique id."""
        return self.add_job(uuid.uuid4().hex, data)

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job, or None if not available."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else None

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None."""
        with self._lock:
            while self._queue:
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
                if job.status is JobStatus.PENDING:
                    break
            else:
                return None

        self._execute(job_id)
        return job_id

    def run_pending(self) -> int:
        """Process every currently queued job. Returns count processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Block until `job_id` finishes; returns its result or None on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    return dict(job.result) if job.result is not None else None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def __len__(self) -> int:
        return len(self._jobs)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status is JobStatus.PENDING)

    # ------------------------------------------------------------------ #
    # Background worker
    # ------------------------------------------------------------------ #
    def start(self) -> "JobQueue":
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        self._running = False
        with self._work_available:
            self._work_available.notify_all()
        thread = getattr(self, "_thread", None)
        if thread is not None:
            thread.join(timeout)

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def _worker_loop(self) -> None:
        while self._running:
            with self._work_available:
                while self._running and not self._queue:
                    self._work_available.wait()
                if not self._running:
                    return
            self.process_next()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.RUNNING

        try:
            result = self._handler(job_id, job.data)
            with self._lock:
                job.result = dict(result) if isinstance(result, dict) else {"value": result}
                job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
        finally:
            with self._lock:
                job.finished_at = time.time()

    @staticmethod
    def _default_handler(job_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "job_id": job_id,
            "status": "completed",
            "echo": dict(data),
            "processed_at": time.time(),
        }


if __name__ == "__main__":
    queue = JobQueue()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.run_pending()  # or: queue.start() ... queue.stop()

    print(queue.get_result("job1"))
    print(queue.get_result("job2"))
    print(queue.get_result("missing"))  # -> None