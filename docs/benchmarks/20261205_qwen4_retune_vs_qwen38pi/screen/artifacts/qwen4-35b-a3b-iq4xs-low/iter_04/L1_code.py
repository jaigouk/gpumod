from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, Optional


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "data": self.data,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
        }


Handler = Callable[[dict], dict]


def default_handler(data: dict) -> dict:
    return {"status": "ok", "echo": data}


class JobQueue:
    """A simple FIFO job queue.

    Jobs are stored internally until processed.  Processing can happen
    either manually (process_next / process_all) or automatically in a
    background worker thread (start / stop).
    """

    def __init__(
        self,
        handler: Optional[Handler] = None,
        auto_start: bool = False,
        poll_interval: float = 0.05,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._handler: Handler = handler or default_handler
        self._poll_interval = poll_interval
        self._lock = threading.RLock()
        self._work_available = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Enqueue a job and return its unique job_id."""
        job_id = job_id or uuid.uuid4().hex
        data = data if data is not None else {}
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
            self._work_available.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status is JobStatus.COMPLETED:
                return dict(job.result) if job.result is not None else {}
            return None

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status.value if job else None

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; returns its result or None."""
        with self._lock:
            if not self._pending:
                return None
            job = self._jobs[self._pending.popleft()]
            job.status = JobStatus.RUNNING
            handler = self._handler

        try:
            result = handler(job.data) or {}
            with self._lock:
                job.result = dict(result)
                job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
            return None
        return job.result

    def process_all(self) -> int:
        """Process every currently pending job. Returns count processed."""
        count = 0
        while self.process_next() is not None or self._has_pending():
            count += 1
            if not self._has_pending():
                break
        return count

    def start(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._stopping.clear()
            self._worker = threading.Thread(
                target=self._run, name="job-queue-worker", daemon=True
            )
            self._worker.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stopping.set()
        with self._lock:
            self._work_available.notify_all()
        worker, self._worker = self._worker, None
        if worker and worker.is_alive():
            worker.join(timeout)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def size(self) -> int:
        return len(self)

    @property
    def pending_ids(self) -> list:
        with self._lock:
            return list(self._pending)

    def _has_pending(self) -> bool:
        with self._lock:
            return bool(self._pending)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        while not self._stopping.is_set():
            with self._lock:
                while not self._pending and not self._stopping.is_set():
                    self._work_available.wait(self._poll_interval)
                if self._stopping.is_set():
                    return
            self.process_next()

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_next()
    print(job_id, queue.get_result(job_id))