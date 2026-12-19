from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional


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


class JobQueue:
    """Simple FIFO job queue with background worker threads."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        workers: int = 1,
        poll_interval: float = 0.05,
    ) -> None:
        self._handler = handler or self._default_handler
        self._jobs: Dict[str, Job] = {}
        self._pending: "queue.Queue[Job]" = queue.Queue()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._workers: List[threading.Thread] = []

        for _ in range(max(1, workers)):
            t = threading.Thread(target=self._worker_loop, args=(poll_interval,), daemon=True)
            t.start()
            self._workers.append(t)

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            job_id = self._unique_id(job_id)
            job = Job(job_id=job_id, data=data)
            self._jobs[job_id] = job

        self._pending.put(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.COMPLETED:
            return None
        return job.result

    def status(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def pending_count(self) -> int:
        return self._pending.qsize()

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for t in self._workers:
            t.join(timeout=timeout)

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    # ---------------------------------------------------------- internals

    def _unique_id(self, job_id: str) -> str:
        if job_id not in self._jobs:
            return job_id
        candidate = f"{job_id}-{uuid.uuid4().hex[:8]}"
        while candidate in self._jobs:
            candidate = f"{job_id}-{uuid.uuid4().hex[:8]}"
        return candidate

    def _worker_loop(self, poll_interval: float) -> None:
        while not self._stop.is_set():
            try:
                job = self._pending.get(timeout=poll_interval)
            except queue.Empty:
                continue

            with self._lock:
                job.status = JobStatus.RUNNING

            try:
                result = self._handler(job.data)
                if not isinstance(result, dict):
                    result = {"value": result}
                with self._lock:
                    job.result = result
                    job.status = JobStatus.COMPLETED
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.status = JobStatus.FAILED

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": dict(data)}