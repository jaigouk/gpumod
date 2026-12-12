from __future__ import annotations

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    """Simple FIFO job queue that stores jobs until they are processed."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        auto_start: bool = False,
    ) -> None:
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._pending: "deque[str]" = deque()
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Add a job to the back of the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._condition:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
            self._condition.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job, or None if not ready."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job

    def status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id, or None if idle."""
        with self._condition:
            while not self._pending:
                return None
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job.status = JobStatus.PROCESSING

        try:
            result = self._handler(dict(job.data))
            job.result = dict(result) if isinstance(result, dict) else {"value": result}
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED

        with self._condition:
            self._condition.notify_all()
        return job_id

    def process_all(self) -> int:
        """Process every currently queued job in FIFO order. Returns count processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Block until the job reaches a terminal state; return its result or None."""
        with self._condition:
            self._condition.wait_for(
                lambda: job_id in self._jobs
                and self._jobs[job_id].status
                in (JobStatus.COMPLETED, JobStatus.FAILED),
                timeout,
            )
            job = self._jobs.get(job_id)
            return dict(job.result) if job and job.status is JobStatus.COMPLETED else None

    # -------------------------------------------------------- worker loop

    def start(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._stop_event.clear()
            self._worker = threading.Thread(target=self._run, name="jobqueue-worker", daemon=True)
            self._worker.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self._worker:
            self._worker.join(timeout)
            self._worker = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            with self._condition:
                while not self._pending and not self._stop_event.is_set():
                    self._condition.wait(0.1)
                if self._stop_event.is_set():
                    break
            self.process_next()

    # ------------------------------------------------------------ internal

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "data": data}