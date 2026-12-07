"""A minimal FIFO job queue with an optional background worker."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional

__all__ = ["Job", "JobQueue", "JobNotFoundError", "DuplicateJobError"]

PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
TERMINAL = (COMPLETED, FAILED)


class JobNotFoundError(KeyError):
    """Raised when a job_id is unknown to the queue."""


class DuplicateJobError(ValueError):
    """Raised when the same job_id is added twice."""


def default_handler(job: "Job") -> Dict[str, Any]:
    """Default processor: echo the payload back as the job result."""
    return {"job_id": job.job_id, "status": COMPLETED, "data": dict(job.data)}


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "data": dict(self.data),
            "status": self.status,
            "result": dict(self.result) if self.result is not None else None,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobQueue:
    """
    Thread-safe FIFO job queue.

    Jobs are stored internally in insertion order and processed in that order,
    either by an explicit call to process_next()/drain() or by a background
    worker thread started with start() (or auto_start=True).
    """

    def __init__(
        self,
        handler: Optional[Callable[[Job], Dict[str, Any]]] = None,
        *,
        auto_start: bool = False,
        maxsize: Optional[int] = None,
    ) -> None:
        self._handler: Callable[[Job], Dict[str, Any]] = handler or default_handler
        self._maxsize = maxsize

        self._jobs: Dict[str, Job] = {}          # job_id -> Job  (all jobs, stored internally)
        self._pending: Deque[str] = deque()      # FIFO ordering of unfinished jobs

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self._worker: Optional[threading.Thread] = None
        self._stopping = False
        self._auto_start = auto_start

        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # Producer API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue (FIFO) and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise DuplicateJobError(f"duplicate job_id: {job_id!r}")
            if self._maxsize is not None and len(self._jobs) >= self._maxsize:
                raise RuntimeError(f"queue is full (maxsize={self._maxsize})")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
            self._cond.notify_all()
        return job_id

    # ------------------------------------------------------------------
    # Consumer API
    # ------------------------------------------------------------------
    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, otherwise None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != COMPLETED or job.result is None:
                return None
            return dict(job.result)

    def get_job(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"unknown job_id: {job_id!r}")
        return job

    def get_status(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"unknown job_id: {job_id!r}")
        return job.status

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> bool:
        """Block until the job finishes; return True if it completed."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return False
                if job.status in TERMINAL:
                    return job.status == COMPLETED
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(remaining)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_next(self, block: bool = False, timeout: Optional[float] = None) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id, or None if idle."""
        deadline = None if not block else (time.monotonic() + timeout if timeout is not None else None)

        with self._lock:
            while not self._pending or self._stopping:
                if not block:
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if not self._pending or self._stopping:
                return None

            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job.status = RUNNING
            job.started_at = time.time()

        try:
            result = self._handler(job)
        except Exception as exc:  # keep the queue alive on handler errors
            with self._lock:
                job.status = FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                self._cond.notify_all()
            return job_id

        with self._lock:
            job.result = result if isinstance(result, dict) else {"result": result}
            job.status = COMPLETED
            job.finished_at = time.time()
            self._cond.notify_all()
        return job_id

    def drain(self, timeout_per_job: Optional[float] = None) -> int:
        """Process all currently pending jobs. Returns the number processed."""
        processed = 0
        while self.process_next(block=True, timeout=timeout_per_job) is not None:
            processed += 1
        return processed

    def start(self) -> None:
        """Start the background worker thread."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopping = False
            self._worker = threading.Thread(target=self._loop, name="jobqueue-worker", daemon=True)
            self._worker.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        """Stop the background worker thread."""
        with self._lock:
            self._stopping = True
            self._cond.notify_all()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout)

    def _loop(self) -> None:
        while True:
            with self._lock:
                stopping = self._stopping
            if stopping:
                return
            if self.process_next(block=True, timeout=0.05) is None and self._stopping:
                return

    # ------------------------------------------------------------------
    # Introspection / dunder helpers
    # ------------------------------------------------------------------
    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def jobs(self) -> list[Dict[str, Any]]:
        with self._lock:
            return [job.as_dict() for job in self._jobs.values()]

    def is_empty(self) -> bool:
        return self.pending_count == 0

    def clear(self) -> int:
        """Drop all pending (unprocessed) jobs. Returns how many were dropped."""
        with self._lock:
            dropped = len(self._pending)
            for job_id in list(self._pending):
                self._jobs.pop(job_id, None)
            self._pending.clear()
            self._cond.notify_all()
            return dropped

    def __len__(self) -> int:
        return self.pending_count

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email", "to": "a@example.com"})

    print("result before processing:", queue.get_result(job_id))  # None
    queue.drain()                                                  # FIFO processing
    print("result after processing: ", queue.get_result(job_id))
    print("status:", queue.get_status(job_id))

    with JobQueue(auto_start=True) as q:
        jid = q.add_job("job3", {"task": "resize_image", "w": 128})
        print(q.wait_for(jid, timeout=5.0), q.get_result(jid))