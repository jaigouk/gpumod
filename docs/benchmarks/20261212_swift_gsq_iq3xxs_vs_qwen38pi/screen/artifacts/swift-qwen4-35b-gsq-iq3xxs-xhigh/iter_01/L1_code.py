"""Minimal FIFO job queue."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional

JobData = Dict[str, object]
JobResult = Dict[str, object]
JobHandler = Callable[[str, JobData], JobResult]

PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"


def default_handler(job_id: str, data: JobData) -> JobResult:
    return {"job_id": job_id, "status": COMPLETED, "data": data}


@dataclass
class Job:
    job_id: str
    data: JobData
    status: str = PENDING
    result: Optional[JobResult] = None
    error: Optional[str] = None


class JobQueue:
    """FIFO queue of jobs, each identified by a unique job_id."""

    def __init__(
        self,
        handler: Optional[JobHandler] = None,
        autostart: bool = False,
    ) -> None:
        self._handler: JobHandler = handler or default_handler
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._done = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job at the back of the queue and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._queue.append(job)
            self._jobs[job_id] = job
            self._done.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, otherwise None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.result is None:
                return None
            return job.result

    def status(self, job_id: str) -> str:
        """Return PENDING / RUNNING / COMPLETED / FAILED for a known job."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else "unknown"

    def process_next(self) -> Optional[JobResult]:
        """Process the oldest pending job and return its result (if any)."""
        job = self._pop_front()
        if job is None:
            return None
        self._execute(job)
        return job.result

    def process_all(self) -> Dict[str, Optional[JobResult]]:
        """Drain the queue in FIFO order; returns {job_id: result_or_None}."""
        outcomes: Dict[str, Optional[JobResult]] = {}
        while True:
            job = self._pop_front()
            if job is None:
                break
            self._execute(job)
            outcomes[job.job_id] = job.result
        return outcomes

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until a result for job_id exists (or timeout expires)."""
        with self._done:
            self._done.wait_for(
                lambda: (job_id in self._jobs and self._jobs[job_id].result is not None)
                or self._jobs.get(job_id) is None
                or self._jobs[job_id].status == FAILED,
                timeout,
            )
        return self.get_result(job_id)

    # ------------------------------------------------------------- worker

    def start(self) -> None:
        """Start a background thread that processes jobs as they arrive."""
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._stop.clear()
            self._worker = threading.Thread(target=self._run, name="job-queue-worker", daemon=True)
            self._worker.start()

    def stop(self, join: bool = True, timeout: Optional[float] = None) -> None:
        """Signal the worker to stop after draining the queue."""
        self._stop.set()
        with self._done:
            self._done.notify_all()
        if join and self._worker:
            self._worker.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self._pop_front()
            if job is None:
                with self._done:
                    if self._queue and not self._stop.is_set():
                        continue
                    self._done.wait_for(lambda: bool(self._queue) or self._stop.is_set())
                continue
            self._execute(job)

    # ----------------------------------------------------------- internals

    def _pop_front(self) -> Optional[Job]:
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = RUNNING
            return job

    def _execute(self, job: Job) -> None:
        try:
            job.result = self._handler(job.job_id, job.data)
            job.status = COMPLETED
        except Exception as exc:  # noqa: BLE001 - errors are recorded on the job
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = FAILED
        finally:
            with self._done:
                self._done.notify_all()

    # -------------------------------------------------------------- dunders

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)