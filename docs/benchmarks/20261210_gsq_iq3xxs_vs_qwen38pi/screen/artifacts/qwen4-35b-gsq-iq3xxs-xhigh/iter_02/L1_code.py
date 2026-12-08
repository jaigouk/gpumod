from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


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
    completed_at: Optional[float] = None


class JobQueue:
    """A minimal FIFO job queue with background workers."""

    def __init__(self, handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: deque[Job] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._handler: Callable[[Dict[str, Any]], Dict[str, Any]] = handler or self.default_handler
        self._accepting = True
        self._workers: List[threading.Thread] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Add a job to the back of the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._not_empty:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if not self._accepting:
                raise RuntimeError("job queue is shutting down")

            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job)
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return job.result

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    @staticmethod
    def default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "echo": data}

    def process_next(self, timeout: float = 0.0) -> Optional[str]:
        """Process a single job (FIFO). Blocks up to `timeout` seconds."""
        job = self._dequeue(timeout)
        if job is None:
            return None
        self._execute(job)
        return job.job_id

    def process_all(self) -> int:
        """Process every job currently queued, in FIFO order."""
        processed = 0
        while True:
            with self._lock:
                job = self._pending.popleft() if self._pending else None
            if job is None:
                return processed
            self._execute(job)
            processed += 1

    def start(self, workers: int = 1) -> None:
        """Start background worker threads that drain the queue."""
        with self._lock:
            if self._workers:
                return
            if workers < 1:
                raise ValueError("workers must be >= 1")
            for i in range(workers):
                thread = threading.Thread(target=self._worker_loop, name=f"job-worker-{i}", daemon=True)
                self._workers.append(thread)
                thread.start()

    def stop(self, join: bool = True, timeout: Optional[float] = None) -> None:
        """Stop accepting new jobs and shut down the workers."""
        with self._not_empty:
            self._accepting = False
            self._not_empty.notify_all()
        if join:
            for thread in self._workers:
                thread.join(timeout)
            self._workers.clear()

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _dequeue(self, timeout: float) -> Optional[Job]:
        deadline = None if timeout <= 0 else time.monotonic() + timeout
        with self._not_empty:
            while True:
                if self._pending:
                    job = self._pending.popleft()
                    job.status = JobStatus.RUNNING
                    return job
                if deadline is None:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._not_empty.wait(remaining)

    def _worker_loop(self) -> None:
        while True:
            job = self._dequeue(timeout=0.05)
            if job is None:
                with self._lock:
                    idle = not self._pending and not self._accepting
                if idle:
                    return
                continue
            self._execute(job)

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job.data)
            job.result = result if isinstance(result, dict) else {"result": result}
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = None
            job.status = JobStatus.FAILED
        finally:
            job.completed_at = time.time()


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.add_job("job3", {"task": "resize_image"})

    queue.start(workers=2)
    while queue.pending_count():
        time.sleep(0.01)

    for jid in (job_id, "job2", "job3"):
        print(jid, queue.get_status(jid), queue.get_result(jid))

    queue.stop()