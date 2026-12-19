"""Basic in-memory FIFO job queue."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobState(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    state: JobState = JobState.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        background: bool = False,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._background = background
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Enqueue a job; returns the job_id."""
        if not job_id:
            raise ValueError("job_id must be non-empty")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
            if self._background:
                self._ensure_worker()
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Result of a completed job, or None if not completed yet."""
        job = self._jobs.get(job_id)
        return job.result if job and job.state == JobState.COMPLETED else None

    def get_state(self, job_id: str) -> Optional[JobState]:
        job = self._jobs.get(job_id)
        return job.state if job else None

    def process_next(self) -> Optional[str]:
        """Process one FIFO job; returns its job_id or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job.state = JobState.PROCESSING

        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            job.result = None
            job.error = f"{type(exc).__name__}: {exc}"
            job.state = JobState.FAILED
        else:
            job.result = dict(result) if isinstance(result, dict) else {"value": result}
            job.state = JobState.COMPLETED
        return job_id

    def process_all(self) -> int:
        """Process every pending job; returns the number processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def __len__(self) -> int:
        return len(self._jobs)

    # -------------------------------------------------------------- worker

    def start_worker(self) -> "JobQueue":
        self._stop.clear()
        self._ensure_worker()
        return self

    def stop_worker(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread:
            self._thread.join(timeout)
            self._thread = None

    def __enter__(self) -> "JobQueue":
        if self._background:
            self.start_worker()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop_worker()

    # ------------------------------------------------------------ internals

    def _ensure_worker(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            with self._condition:
                while not self._pending and not self._stop.is_set():
                    self._condition.wait(timeout=0.5)
                if self._pending:
                    job_id = self._pending.popleft()
                    job = self._jobs[job_id]
                    job.state = JobState.PROCESSING
            self.process_next()

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", **data}