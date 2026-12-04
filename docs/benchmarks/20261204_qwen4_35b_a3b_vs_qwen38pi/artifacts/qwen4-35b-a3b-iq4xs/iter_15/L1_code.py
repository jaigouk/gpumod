from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional


JobHandler = Callable[[Dict[str, Any]], Dict[str, Any]]


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = "pending"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class JobQueue:
    """A simple FIFO job queue with background worker threads."""

    def __init__(
        self,
        handler: Optional[JobHandler] = None,
        workers: int = 1,
        default_timeout: float = 30.0,
        poll_timeout: float = 0.1,
    ) -> None:
        self._queue: "queue.Queue[Job]" = queue.Queue()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._results: Dict[str, Dict[str, Any]] = {}
        self._done = threading.Semaphore(0)
        self._shutdown = threading.Event()
        self._default_timeout = default_timeout
        self._poll_timeout = poll_timeout
        self._handler = handler or self._default_handler
        self._workers = [
            threading.Thread(target=self._worker, daemon=True, name=f"job-worker-{i}")
            for i in range(max(1, workers))
        ]
        for w in self._workers:
            w.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=data)
            self._jobs[job_id] = job

        self._queue.put(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the result of a completed job, or None if not ready/unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "completed":
                return None
            return dict(job.result) if job.result is not None else None

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def wait(self, job_id: str, timeout: Optional[float] = None) -> bool:
        """Block until the job completes/fails. True if it finished."""
        deadline = time.monotonic() + (self._default_timeout if timeout is None else timeout)
        while time.monotonic() < deadline:
            with self._lock:
                job = self._jobs.get(job_id)
                if job and job.status in ("completed", "failed"):
                    return True
            time.sleep(self._poll_timeout)
        return False

    def size(self) -> int:
        """Number of jobs still pending/running."""
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("pending", "running"))

    def clear(self) -> None:
        """Discard any not-yet-started jobs."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def shutdown(self, wait: bool = True) -> None:
        """Stop worker threads; drain queued jobs first if wait=True."""
        self._shutdown.set()
        if wait:
            for _ in self._workers:
                self._queue.put(_SENTINEL)
            for w in self._workers:
                w.join()
        else:
            for _ in self._workers:
                self._queue.put(_SENTINEL)

    # ------------------------------------------------------ context manager

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(wait=True)

    # ------------------------------------------------------------- internals

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "echo": dict(data)}

    def _worker(self) -> None:
        while not self._shutdown.is_set():
            try:
                job = self._queue.get(timeout=self._poll_timeout)
            except queue.Empty:
                continue
            if job is _SENTINEL:
                self._queue.task_done()
                break
            try:
                self._run(job)
            finally:
                self._queue.task_done()
                self._done.release()

    def _run(self, job: Job) -> None:
        with self._lock:
            job.status = "running"
        try:
            result = self._handler(job.data)
            if result is None:
                result = {}
            with self._lock:
                job.result = dict(result)
                job.status = "completed"
                self._results[job.job_id] = dict(result)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.result = {"status": "failed", "error": job.error}
                self._results[job.job_id] = dict(job.result)
            traceback.print_exc()


class _Sentinel:
    pass


_SENTINEL = _Sentinel()