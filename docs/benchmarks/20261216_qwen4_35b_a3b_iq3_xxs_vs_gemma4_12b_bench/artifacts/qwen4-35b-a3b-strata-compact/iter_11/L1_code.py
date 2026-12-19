"""A minimal FIFO job queue."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


class JobQueueError(Exception):
    """Base error for JobQueue failures."""


class DuplicateJobIDError(JobQueueError):
    """Raised when a job_id is already present in the queue."""


class UnknownJobIDError(JobQueueError):
    """Raised when a job_id is not present in the queue."""


@dataclass
class Job:
    job_id: str
    data: Dict[str, object]
    status: str = "pending"          # pending | running | completed | failed
    result: Optional[Dict[str, object]] = None
    error: Optional[str] = None


class JobQueue:
    """A simple, thread-safe FIFO job queue.

    Jobs are stored internally (in insertion order) and processed
    first-in, first-out. Results are keyed by the unique ``job_id``.
    """

    def __init__(
        self,
        processor: Optional[Callable[[Dict[str, object]], Dict[str, object]]] = None,
        auto_process: bool = False,
        poll_interval: float = 0.05,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._queue: deque[Job] = deque()
        self._lock = threading.RLock()
        self._processor = processor or self._default_processor
        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._poll_interval = poll_interval
        if auto_process:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")

        with self._lock:
            if job_id in self._jobs:
                raise DuplicateJobIDError(f"job_id already exists: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status != "completed" or job.result is None:
                return None
            return dict(job.result)

    def get_status(self, job_id: str) -> str:
        """Return the job's status: pending, running, completed or failed."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job is not None else "unknown"

    def is_complete(self, job_id: str) -> bool:
        return self.get_status(job_id) == "completed"

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job; return its job_id or None."""
        with self._lock:
            job = self._queue.popleft() if self._queue else None
        if job is None:
            return None
        self._execute(job)
        return job.job_id

    def run_pending(self) -> int:
        """Process every job currently in the queue; return count processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes, then return its result (or None)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            status = self.get_status(job_id)
            if status in ("completed", "failed"):
                return self.get_result(job_id)
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(self._poll_interval)

    def start(self) -> None:
        """Start a background worker thread that drains the queue."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._worker_loop, name="job-queue-worker", daemon=True
            )
        self._worker.start()

    def stop(self) -> None:
        """Stop the background worker thread."""
        with self._lock:
            self._running = False
            worker = self._worker
            self._worker = None
        if worker is not None:
            worker.join(timeout=1.0)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ----------------------------------------------------------- internals

    def _worker_loop(self) -> None:
        while self._running:
            if self.pending_count() == 0:
                time.sleep(self._poll_interval)
                continue
            self.process_next()

    def _execute(self, job: Job) -> None:
        with self._lock:
            job.status = "running"
        try:
            result = self._processor(job.data)
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
        else:
            if not isinstance(result, dict):
                result = {"value": result}
            with self._lock:
                job.status = "completed"
                job.result = dict(result)

    @staticmethod
    def _default_processor(data: Dict[str, object]) -> Dict[str, object]:
        return {"status": "ok", "echo": dict(data)}

    # ----------------------------------------------------- context manager

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


if __name__ == "__main__":
    queue = JobQueue()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "summarise"})

    queue.run_pending()  # process in FIFO order

    print(queue.get_result(job_id))          # {'status': 'ok', 'echo': {...}}
    print(queue.get_result("job2"))
    print(queue.get_status("job1"))          # completed
    print(queue.get_result("missing"))       # None