from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Callable, Deque, Dict, Optional


class Job:
    """Internal representation of a queued job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    __slots__ = ("job_id", "data", "status", "result", "error", "created_at")

    def __init__(self, job_id: str, data: dict) -> None:
        self.job_id = job_id
        self.data = dict(data)
        self.status = Job.PENDING
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.created_at = time.time()


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        worker: bool = False,
        poll_interval: float = 0.05,
    ) -> None:
        self._pending: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._poll_interval = poll_interval
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if worker:
            self.start_worker()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        with self._not_empty:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id, data)
            self._jobs[job_id] = job
            self._pending.append(job)
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != Job.COMPLETED:
                return None
            return dict(job.result or {})

    # ------------------------------------------------------------ Processing

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; returns its result, or None if empty."""
        with self._not_empty:
            if not self._pending:
                return None
            job = self._pending.popleft()
            job.status = Job.PROCESSING

        try:
            job.result = dict(self._handler(job.data))
            job.status = Job.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = Job.FAILED

        return self.get_result(job.job_id)

    def process_all(self) -> int:
        """Process every pending job; returns the number processed."""
        count = 0
        while self.process_next() is not None or self._pending:
            count += 1
            if not self._pending:
                break
        return count

    # --------------------------------------------------------------- Worker

    def start_worker(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def stop_worker(self, timeout: float = 1.0) -> None:
        self._stop.set()
        with self._not_empty:
            self._not_empty.notify_all()
        if self._worker:
            self._worker.join(timeout)
            self._worker = None

    def _run_worker(self) -> None:
        while not self._stop.is_set():
            with self._not_empty:
                while not self._pending and not self._stop.is_set():
                    self._not_empty.wait(self._poll_interval)
                if self._pending:
                    job = self._pending.popleft()
                    job.status = Job.PROCESSING
            try:
                job.result = dict(self._handler(job.data))
                job.status = Job.COMPLETED
            except Exception as exc:  # noqa: BLE001
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = Job.FAILED

    # -------------------------------------------------------------- Introspection

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    def is_empty(self) -> bool:
        with self._lock:
            return not self._pending

    @staticmethod
    def new_job_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "task": data.get("task")}

    def __enter__(self) -> "JobQueue":
        self.start_worker()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop_worker()