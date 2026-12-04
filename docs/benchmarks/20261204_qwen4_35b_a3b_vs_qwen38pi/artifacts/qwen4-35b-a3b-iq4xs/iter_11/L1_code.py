from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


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


def default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "completed", "echo": data}


class JobQueue:
    """Minimal FIFO job queue with background processing."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        autostart: bool = True,
        maxsize: int = 0,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: "queue.Queue[Job]" = queue.Queue(maxsize=maxsize)
        self._lock = threading.RLock()
        self._handler = handler or default_handler
        self._stop_event = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._workers: list[threading.Thread] = []
        self._autostart = autostart
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
        self._pending.put(job)
        self._idle.clear()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else {}

    def get_status(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def wait(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until the job finishes; returns its result or None."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                job = self._jobs.get(job_id)
                if job and job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    return dict(job.result) if job.result is not None else None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def pending_count(self) -> int:
        return self._pending.qsize()

    def process_all(self, timeout: float = 30.0) -> bool:
        """Synchronously drain the queue (useful without background threads)."""
        deadline = time.monotonic() + timeout
        while self._pending.qsize() or not self._idle.wait(0.05):
            if time.monotonic() > deadline:
                return False
        return True

    # ------------------------------------------------------- worker threads

    def start(self, num_workers: int = 1) -> None:
        with self._lock:
            if self._workers:
                return
            self._stop_event.clear()
            for i in range(max(1, num_workers)):
                t = threading.Thread(
                    target=self._run, name=f"job-queue-worker-{i}", daemon=True
                )
                self._workers.append(t)
                t.start()

    def stop(self, wait: bool = True, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if wait:
            deadline = time.monotonic() + timeout
            for t in self._workers:
                remaining = max(0.0, deadline - time.monotonic())
                t.join(remaining)
        with self._lock:
            self._workers.clear()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._pending.get(timeout=0.05)
            except queue.Empty:
                if self._pending.empty():
                    self._idle.set()
                continue
            try:
                self._execute(job)
            finally:
                self._pending.task_done()
            if self._pending.empty():
                self._idle.set()

    def _execute(self, job: Job) -> None:
        with self._lock:
            job.status = JobStatus.RUNNING
        try:
            result = self._handler(dict(job.data))
            with self._lock:
                job.result = dict(result) if isinstance(result, dict) else {"result": result}
                job.status = JobStatus.COMPLETED
                job.finished_at = time.time()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
                job.finished_at = time.time()

    # ------------------------------------------------------------ lifecycle

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()