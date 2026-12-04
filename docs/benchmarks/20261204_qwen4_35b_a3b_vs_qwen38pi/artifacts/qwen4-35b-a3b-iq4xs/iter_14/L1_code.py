"""A minimal FIFO job queue with background processing."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any] = field(default_factory=dict)
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None


class JobQueue:
    """FIFO job queue.

    Jobs are appended in order, processed first-in-first-out, and their
    results are retrievable by job_id once processing completes.
    """

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        autostart: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler: Callable[[Dict[str, Any]], Dict[str, Any]] = (
            handler or self._default_handler
        )
        self._running = False
        self._worker: Optional[threading.Thread] = None

        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._not_empty:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a finished job, otherwise None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in (JobStatus.DONE, JobStatus.FAILED):
                return job.result
            return None

    # ------------------------------------------------- synchronous control

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = JobStatus.RUNNING
        self._execute(job)
        return job.job_id

    def process_all(self) -> int:
        """Process every queued job synchronously. Returns count processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Block until the job finishes and return its result (or None on timeout)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            finished = threading.Condition(self._lock)
            while job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                finished.wait(timeout)
            return job.result

    # ---------------------------------------------------- worker lifecycle

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._run, name="job-queue-worker", daemon=True
            )
            self._worker.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        with self._not_empty:
            self._running = False
            self._not_empty.notify_all()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout)
        with self._lock:
            self._worker = None

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    # ---------------------------------------------------------- inspection

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    def status_of(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    # ----------------------------------------------------------- internals

    def _run(self) -> None:
        while True:
            with self._not_empty:
                while not self._queue and self._running:
                    self._not_empty.wait()
                if not self._running and not self._queue:
                    return
                if not self._queue:
                    continue
                job = self._queue.popleft()
                job.status = JobStatus.RUNNING
            self._execute(job)

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(dict(job.data))
        except Exception as exc:  # noqa: BLE001 - isolated per-job failure
            with self._lock:
                job.status = JobStatus.FAILED
                job.result = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            with self._lock:
                job.status = JobStatus.DONE
                job.result = result if isinstance(result, dict) else {"value": result}
        with self._lock:
            self._lock.notify_all()

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "data": data}


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    print(job_id, queue.get_result(job_id))