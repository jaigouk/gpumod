from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Optional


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


class JobQueue:
    """A simple FIFO job queue."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        maxsize: Optional[int] = None,
    ) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._maxsize = maxsize
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job at the back of the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if self._maxsize is not None and len(self._queue) >= self._maxsize:
                raise RuntimeError("job queue is full")

            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
            self._not_empty.notify()
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if unknown/not done."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def has_result(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return job is not None and job.status == JobStatus.COMPLETED

    def wait_for_result(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until the job completes (or the queue stops) and return its result."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    return dict(job.result) if job.status == JobStatus.COMPLETED else None
                if not self._running:
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._not_empty.wait(remaining if remaining is not None else 0.5)

    def run_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id, or None if empty."""
        with self._lock:
            job = self._queue.popleft() if self._queue else None
            if job is None:
                return None
            job.status = JobStatus.RUNNING

        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
            return job.job_id

        with self._lock:
            job.status = JobStatus.COMPLETED
            job.result = dict(result) if isinstance(result, dict) else {"result": result}
        return job.job_id

    def process_pending(self, batch_size: Optional[int] = None) -> int:
        """Drain all currently queued jobs. Returns how many were processed."""
        processed = 0
        while batch_size is None or processed < batch_size:
            if self.run_next() is None:
                break
            processed += 1
        return processed

    def run_forever(self, poll_interval: float = 0.05) -> None:
        """Background worker loop: process jobs as they arrive."""
        self._running = True
        while self._running:
            if self.run_next() is None:
                with self._lock:
                    self._not_empty.wait(poll_interval)
        self._running = False
        self._not_empty.notify_all()

    def start_worker(self) -> "JobQueue":
        self._thread = threading.Thread(target=self.run_forever, daemon=True)
        self._thread.start()
        return self

    def stop_worker(self) -> None:
        self._running = False
        self._not_empty.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    # ------------------------------------------------------------- metadata

    def size(self) -> int:
        """Number of jobs waiting to be processed."""
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def pending_ids(self) -> list[str]:
        with self._lock:
            return [job.job_id for job in self._queue]

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue pending={len(self._queue)} tracked={len(self._jobs)}>"

    # ------------------------------------------------------------- internals

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": dict(data)}

    # --------------------------------------------------------- context manager

    def __enter__(self) -> "JobQueue":
        return self.start_worker()

    def __exit__(self, *_: object) -> None:
        self.stop_worker()


if __name__ == "__main__":
    queue = JobQueue()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.process_pending()  # FIFO: job1, then job2

    print(queue.pending_ids())        # []
    print(queue.get_result("job1"))   # {'status': 'ok', 'echo': {...}}
    print(queue.get_result("job3"))   # None