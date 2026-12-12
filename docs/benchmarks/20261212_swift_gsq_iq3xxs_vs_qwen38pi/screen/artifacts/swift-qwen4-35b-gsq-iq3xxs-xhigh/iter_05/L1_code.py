from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Optional

PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobQueue:
    """Minimal FIFO job queue.

    Jobs are stored internally in insertion order until they are processed.
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: Deque[str] = deque()
        self._lock = threading.RLock()
        self._pending_cv = threading.Condition(self._lock)
        self._completed_cv = threading.Condition(self._lock)
        self._handler = handler if handler is not None else self._default_handler
        self._stop = False
        self._worker: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ api

    def add_job(self, job_id: str, data: dict) -> str:
        """Queue a job; returns its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._order.append(job_id)
            self._pending_cv.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != DONE:
                return None
            return dict(job.result or {})

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes and return its result (None on failure)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._completed_cv:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    raise KeyError(f"unknown job_id: {job_id!r}")
                if job.status in (DONE, FAILED):
                    return dict(job.result or {}) if job.status == DONE else None
                if deadline is None:
                    self._completed_cv.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._completed_cv.wait(remaining)

    def status(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else "missing"

    def pending_count(self) -> int:
        with self._lock:
            return len(self._order)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ---------------------------------------------------------- processing

    def next_job(self) -> Optional[Job]:
        """Pop the oldest pending job and return it as RUNNING."""
        with self._lock:
            while self._order:
                job_id = self._order.popleft()
                job = self._jobs[job_id]
                if job.status == PENDING:
                    job.status = RUNNING
                    return job
            return None

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; returns its result or None."""
        job = self.next_job()
        if job is None:
            return None
        return self._run_job(job)

    def process_all(self) -> None:
        """Drain the queue in FIFO order."""
        while self.process_next() is not None:
            pass

    def start(self) -> "JobQueue":
        """Spawn a background worker thread."""
        with self._lock:
            self._stop = False
            self._worker = threading.Thread(target=self._loop, name="jobqueue-worker", daemon=True)
            self._worker.start()
        return self

    def stop(self, join: bool = True) -> None:
        with self._pending_cv:
            self._stop = True
            self._pending_cv.notify_all()
        worker, self._worker = self._worker, None
        if worker is not None and join:
            worker.join()

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ----------------------------------------------------------- internals

    def _loop(self) -> None:
        while True:
            with self._pending_cv:
                while not self._order and not self._stop:
                    self._pending_cv.wait(0.1)
                if self._stop and not self._order:
                    return
            self.process_next()

    def _run_job(self, job: Job) -> Optional[dict]:
        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                self._completed_cv.notify_all()
            return None
        with self._lock:
            job.status = DONE
            job.result = dict(result) if isinstance(result, dict) else {"value": result}
            job.finished_at = time.time()
            self._completed_cv.notify_all()
        return job.result

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"echo": data, "processed_at": time.time()}