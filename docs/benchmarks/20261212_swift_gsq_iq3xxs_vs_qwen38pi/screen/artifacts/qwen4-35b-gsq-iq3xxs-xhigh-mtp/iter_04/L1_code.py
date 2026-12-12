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
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "data": self.data,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobQueue:
    """Minimal FIFO job queue with unique job ids and per-job results."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        auto_start: bool = False,
        poll_interval: float = 0.05,
    ) -> None:
        self._pending: Deque[Job] = deque()          # FIFO storage
        self._jobs: Dict[str, Job] = {}              # job_id -> Job
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._handler = handler or self._default_handler
        self._poll_interval = poll_interval
        if auto_start:
            self.start()

    # ---------------- public API ----------------

    def add_job(self, job_id: Optional[str] = None, data: Optional[Dict[str, Any]] = None) -> str:
        """Enqueue a job (FIFO tail) and return its unique job_id."""
        job_id = job_id or uuid.uuid4().hex
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data or {}))
            self._jobs[job_id] = job
            self._pending.append(job)
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else None

    # ---------------- processing ----------------

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id, or None if empty."""
        job = self._pop_pending()
        if job is None:
            return None
        self._execute(job)
        return job.job_id

    def process_all(self) -> int:
        """Drain the queue. Returns the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def start(self) -> None:
        """Start a background worker thread."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(target=self._run, name="job-queue-worker", daemon=True)
            self._worker.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the background worker thread."""
        with self._lock:
            worker = self._worker
            self._worker = None
        self._stop_event.set()
        with self._not_empty:
            self._not_empty.notify_all()
        if worker is not None:
            worker.join(timeout)

    # ---------------- introspection ----------------

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def total_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def pending_ids(self) -> list:
        with self._lock:
            return [job.job_id for job in self._pending]

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            result = self.get_result(job_id)
            if result is not None:
                return result
            with self._lock:
                job = self._jobs.get(job_id)
            if job is None or job.status is JobStatus.FAILED:
                return None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(self._poll_interval)

    def __len__(self) -> int:
        return self.pending_count

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __repr__(self) -> str:
        return f"<JobQueue pending={self.pending_count} total={self.total_count}>"

    # ---------------- internals ----------------

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "output": data}

    def _pop_pending(self) -> Optional[Job]:
        with self._lock:
            if not self._pending:
                return None
            job = self._pending.popleft()          # FIFO head
            job.status = JobStatus.RUNNING
            job.started_at = time.time()
            return job

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job.data)
            if not isinstance(result, dict):
                result = {"value": result}
            with self._lock:
                job.result = result
                job.status = JobStatus.COMPLETED
                job.finished_at = time.time()
        except Exception as exc:                   # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
                job.finished_at = time.time()
        finally:
            with self._not_empty:
                self._not_empty.notify_all()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            job = self._next_job()
            if job is None:
                continue
            self._execute(job)

    def _next_job(self) -> Optional[Job]:
        with self._not_empty:
            while not self._pending and not self._stop_event.is_set():
                self._not_empty.wait(self._poll_interval)
            if self._stop_event.is_set() and not self._pending:
                return None
            return self._pending.popleft()


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job(job_id=None, data={"task": "other"})

    queue.process_all()

    print(queue.get_result(job_id))   # {'status': 'completed', 'output': {'task': 'process_data'}}
    print(queue.status(job_id))       # JobStatus.COMPLETED
    print(queue.get_result("missing"))  # None