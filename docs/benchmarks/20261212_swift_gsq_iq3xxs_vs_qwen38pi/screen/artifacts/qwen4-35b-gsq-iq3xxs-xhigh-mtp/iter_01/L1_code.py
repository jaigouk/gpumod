from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Callable, Deque, Dict, Optional


class JobStatus:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Job:
    __slots__ = ("job_id", "data", "status", "result", "error")

    def __init__(self, job_id: str, data: dict) -> None:
        self.job_id = job_id
        self.data = dict(data)
        self.status = JobStatus.PENDING
        self.result: Optional[dict] = None
        self.error: Optional[str] = None


class JobQueue:
    """Minimal in-memory FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._queue: Deque[str] = deque()          # FIFO of pending job_ids
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._running = False
        self._worker: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not job_id:
            job_id = uuid.uuid4().hex
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"job_id {job_id!r} already exists")
            self._jobs[job_id] = Job(job_id, data)
            self._queue.append(job_id)
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, otherwise None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None."""
        with self._lock:
            if not self._queue:
                return None
            job = self._jobs[self._queue.popleft()]
            job.status = JobStatus.RUNNING

        try:
            result = self._handler(job.data)
        except Exception as exc:                     # noqa: BLE001
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                self._not_empty.notify_all()
            return job.job_id

        with self._lock:
            job.status = JobStatus.COMPLETED
            job.result = dict(result) if isinstance(result, dict) else {"value": result}
            self._not_empty.notify_all()
        return job.job_id

    def process_all(self) -> int:
        """Drain the queue. Returns the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    # ------------------------------------------------------------------ #
    # Background worker
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker = threading.Thread(target=self._run, daemon=True)
            self._worker.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        with self._lock:
            self._running = False
            self._not_empty.notify_all()
        worker = self._worker
        if worker and worker is not threading.current_thread():
            worker.join(timeout)

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    return
                while not self._queue and self._running:
                    self._not_empty.wait()
                if not self._running:
                    return
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
                job.status = JobStatus.RUNNING
            try:
                result = self._handler(job.data)
            except Exception as exc:                 # noqa: BLE001
                with self._lock:
                    job.status = JobStatus.FAILED
                    job.error = f"{type(exc).__name__}: {exc}"
                    self._not_empty.notify_all()
                continue
            with self._lock:
                job.status = JobStatus.COMPLETED
                job.result = dict(result) if isinstance(result, dict) else {"value": result}
                self._not_empty.notify_all()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until job_id is COMPLETED/FAILED; return its result or None."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            while job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._not_empty.wait(remaining if remaining is not None else 0.1)
            if job.status != JobStatus.COMPLETED:
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def pending_ids(self) -> list[str]:
        with self._lock:
            return list(self._queue)

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"input": dict(data), "status": "completed"}

    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


if __name__ == "__main__":
    queue = JobQueue(handler=lambda d: {"processed": d.get("task"), "ok": True})
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    print(job_id, queue.get_result(job_id))