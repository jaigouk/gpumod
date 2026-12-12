from __future__ import annotations

import threading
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


def _default_handler(job: Job) -> Dict[str, Any]:
    return {"job_id": job.job_id, "status": "ok", "echo": job.data}


class JobQueue:
    """Minimal FIFO job queue with background worker support."""

    def __init__(
        self,
        handler: Optional[Callable[[Job], Dict[str, Any]]] = None,
        autostart: bool = False,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._lock = threading.Lock()
        self._signal = threading.Condition(self._lock)
        self._handler: Callable[[Job], Dict[str, Any]] = handler or _default_handler
        self._worker: Optional[threading.Thread] = None
        self._stop = False
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        job = Job(job_id=job_id, data=dict(data or {}))
        with self._lock:
            self._jobs[job_id] = job
            self._pending.append(job_id)
            self._signal.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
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

    # ------------------------------------------------------- processing

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop = False
            self._worker = threading.Thread(target=self._run_loop, daemon=True, name="job-queue")
            self._worker.start()

    def stop(self, wait: bool = True) -> None:
        with self._lock:
            self._stop = True
            self._signal.notify_all()
        if wait and self._worker is not None:
            self._worker.join()

    def process_pending(self) -> int:
        """Synchronously process every currently queued job. Returns count processed."""
        count = 0
        while True:
            with self._lock:
                if not self._pending:
                    return count
                job_id = self._pending.popleft()
                job = self._jobs[job_id]
                job.status = JobStatus.RUNNING
            self._execute(job)
            count += 1

    def wait_for_completion(self, job_id: str, timeout: Optional[float] = None) -> bool:
        with self._signal:
            return self._signal.wait_for(
                lambda: job_id not in self._pending, timeout=timeout
            )

    # -------------------------------------------------------- internals

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._stop:
                    self._signal.wait()
                if not self._pending:
                    return
                job_id = self._pending.popleft()
                job = self._jobs[job_id]
                job.status = JobStatus.RUNNING
            self._execute(job)

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                self._signal.notify_all()
        else:
            with self._lock:
                job.status = JobStatus.COMPLETED
                job.result = result if isinstance(result, dict) else {"result": result}
                self._signal.notify_all()

    # ------------------------------------------------------- inspection

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs