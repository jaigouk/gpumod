from __future__ import annotations

import threading
from collections import deque
from typing import Any, Callable, Dict, Optional


class JobQueue:
    """Simple FIFO job queue.

    Jobs are stored internally until processed; results are retrievable by job_id.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, handler: Optional[Callable[[dict], Any]] = None) -> None:
        self._queue: deque[str] = deque()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._work_available = threading.Condition(self._lock)
        self._running = False
        self._worker: Optional[threading.Thread] = None
        self._handler = handler if handler is not None else (lambda data: dict(data))

    # ------------------------- public API -------------------------

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {"data": dict(data), "status": self.PENDING, "result": None}
            self._queue.append(job_id)
            self._work_available.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != self.COMPLETED:
                return None
            return job["result"]

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else job["status"]

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job synchronously. Returns job_id or None."""
        with self._lock:
            if not self._queue:
                return None
            job_id = self._queue.popleft()
            job = self._jobs[job_id]
            job["status"] = self.RUNNING
        self._execute(job_id)
        return job_id

    def process_all(self) -> int:
        """Process every pending job synchronously. Returns number processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def start(self) -> "JobQueue":
        """Start a background worker thread."""
        with self._lock:
            if self._running:
                return self
            self._running = True
            self._worker = threading.Thread(target=self._loop, daemon=True, name="JobQueueWorker")
            self._worker.start()
        return self

    def stop(self, timeout: Optional[float] = None) -> None:
        with self._lock:
            self._running = False
            self._work_available.notify_all()
            worker = self._worker
            self._worker = None
        if worker is not None:
            worker.join(timeout)

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ------------------------- internals -------------------------

    def _loop(self) -> None:
        while True:
            with self._lock:
                while not self._queue and self._running:
                    self._work_available.wait()
                if not self._running and not self._queue:
                    return
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
                job["status"] = self.RUNNING
            self._execute(job_id)

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            data = job["data"]
        try:
            result = self._handler(dict(data))
            if not isinstance(result, dict):
                result = {"value": result}
            with self._lock:
                job["result"] = result
                job["status"] = self.COMPLETED
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job["result"] = {"error": f"{type(exc).__name__}: {exc}"}
                job["status"] = self.FAILED