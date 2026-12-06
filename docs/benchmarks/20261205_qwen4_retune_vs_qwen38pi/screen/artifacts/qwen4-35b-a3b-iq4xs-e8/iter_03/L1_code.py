from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    done: bool = False


class JobQueue:
    """A minimal FIFO job queue with background processing."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        autostart: bool = True,
    ) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._idle = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._running = False
        self._worker: Optional[threading.Thread] = None
        self._shutdown = False

        if autostart:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id is None:
            raise ValueError("job_id must not be None")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
            self._work_available.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not ready."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or not job.done:
                return None
            return job.result

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return bool(job and job.done)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    # ------------------------------------------------------------------ #
    # Worker control
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._lock:
            if self._running or self._shutdown:
                return
            self._running = True
            self._worker = threading.Thread(
                target=self._run, name="JobQueueWorker", daemon=True
            )
            self._worker.start()

    def stop(self, wait: bool = False) -> None:
        with self._lock:
            self._shutdown = True
            self._work_available.notify_all()
        if self._worker is not None:
            if wait:
                self._worker.join()
            self._worker = None
        with self._lock:
            self._running = False

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """Block until every queued job has been processed."""
        with self._idle:
            return self._idle.wait_for(lambda: not self._queue, timeout)

    def process_all(self) -> None:
        """Synchronously drain the queue (useful for tests / scripts)."""
        while True:
            job = self._next_job()
            if job is None:
                return
            self._execute(job)

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc_info) -> None:
        self.wait_all()
        self.stop(wait=True)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "data": dict(data)}

    def _next_job(self) -> Optional[Job]:
        with self._lock:
            while not self._queue and not self._shutdown:
                self._work_available.wait()
            if not self._queue:
                return None
            return self._queue.popleft()

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job.data)
            if not isinstance(result, dict):
                result = {"value": result}
            job.result = result
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = {"status": "failed", "error": job.error}
        finally:
            job.done = True
            with self._lock:
                self._idle.notify_all()

    def _run(self) -> None:
        while True:
            job = self._next_job()
            if job is None:
                break
            self._execute(job)
        with self._lock:
            self._running = False


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.wait_all(timeout=5)
    print(queue.get_result(job_id))
    queue.stop(wait=True)