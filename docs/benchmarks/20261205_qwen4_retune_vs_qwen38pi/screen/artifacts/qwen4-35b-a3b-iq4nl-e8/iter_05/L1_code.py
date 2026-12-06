"""Basic in-memory FIFO job queue."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional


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


Handler = Callable[[Dict[str, Any]], Dict[str, Any]]


def default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
    """Trivial handler used when no custom handler is supplied."""
    return {"status": "completed", "echo": data}


class JobQueue:
    """Simple job queue: jobs are stored internally and processed in FIFO order."""

    def __init__(
        self,
        handler: Optional[Handler] = None,
        autostart: bool = False,
        poll_interval: float = 0.1,
    ) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._jobs: Dict[str, Job] = {}
        self._fifo: Deque[str] = deque()
        self._handler: Handler = handler if handler is not None else default_handler
        self._stop = threading.Event()
        self._poll_interval = poll_interval
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._cond:
            if job_id in self._jobs:
                raise ValueError(f"job_id {job_id!r} already exists")
            self._jobs[job_id] = Job(job_id=job_id, data=data)
            self._fifo.append(job_id)
            self._cond.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, otherwise None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return job.result

    def get_status(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> str | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job synchronously. Returns its job_id."""
        with self._cond:
            while self._fifo:
                job = self._jobs[self._fifo.popleft()]
                job.status = JobStatus.RUNNING
                break
            else:
                return None

        self._run(job)
        return job.job_id

    def process_all(self) -> int:
        """Process every pending job. Returns the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def pending_count(self) -> int:
        with self._lock:
            return len(self._fifo)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    # ------------------------------------------------------------- worker

    def start(self) -> "JobQueue":
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._stop.clear()
                self._worker = threading.Thread(
                    target=self._loop, name="JobQueue-worker", daemon=True
                )
                self._worker.start()
        return self

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def join(self, timeout: Optional[float] = None) -> None:
        if self._worker is not None:
            self._worker.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                while not self._fifo and not self._stop.is_set():
                    self._cond.wait(self._poll_interval)
                if self._stop.is_set() and not self._fifo:
                    return
                job = self._jobs[self._fifo.popleft()]
                job.status = JobStatus.RUNNING
            self._run(job)

    def _run(self, job: Job) -> None:
        try:
            result = self._handler(job.data)
            if not isinstance(result, dict):
                result = {"status": "completed", "result": result}
            job.result = result
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = {"status": "failed", "error": job.error}
            job.status = JobStatus.FAILED
        finally:
            with self._cond:
                self._cond.notify_all()

    # -------------------------------------------------- context manager

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    print(job_id, queue.get_result("job1"))