from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from typing import Callable, Dict, Optional


class JobQueue:
    """A minimal FIFO job queue with result storage."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None,
                 poll_interval: float = 0.05) -> None:
        self._lock = threading.RLock()
        self._fifo: deque[str] = deque()            # pending job ids, in arrival order
        self._jobs: Dict[str, dict] = {}            # job_id -> job record
        self._results: Dict[str, dict] = {}         # job_id -> result
        self._handler = handler or (lambda data: {"status": "ok", "data": data})
        self._poll_interval = poll_interval
        self._wake = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"job_id '{job_id}' already exists")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": dict(data),
                "status": self.PENDING,
                "result": None,
            }
            self._fifo.append(job_id)

        self._wake.set()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != self.COMPLETED:
                return None
            return dict(job["result"])

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def wait_for_result(self, job_id: str, timeout: float = 5.0) -> Optional[dict]:
        """Block until the job completes; returns None on timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.get_result(job_id)
            if result is not None:
                return result
            if self.get_status(job_id) == self.FAILED:
                return None
            time.sleep(self._poll_interval)
        return None

    def size(self) -> int:
        with self._lock:
            return len(self._jobs)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._fifo)

    # ----------------------------------------------------------- Processing

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job synchronously. Returns its job_id."""
        with self._lock:
            if not self._fifo:
                return None
            job_id = self._fifo.popleft()
            job = self._jobs[job_id]
            job["status"] = self.PROCESSING

        try:
            result = self._handler(job["data"])
            with self._lock:
                job["status"] = self.COMPLETED
                job["result"] = result if result is not None else {}
                self._results[job["job_id"]] = dict(job["result"])
        except Exception as exc:  # pragma: no cover - depends on handler
            with self._lock:
                job["status"] = self.FAILED
                job["result"] = {"error": repr(exc)}
            raise

        return job_id

    def process_all(self) -> None:
        """Drain the queue, processing every pending job in FIFO order."""
        while self.process_next() is not None:
            pass

    def start_worker(self) -> "JobQueue":
        if self._worker is not None and self._worker.is_alive():
            return self
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, name="JobQueueWorker",
                                        daemon=True)
        self._worker.start()
        return self

    def stop_worker(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.process_next()
            except Exception:
                pass
            self._wake.wait(self._poll_interval)
            self._wake.clear()

    def __enter__(self) -> "JobQueue":
        return self.start_worker()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop_worker()


if __name__ == "__main__":
    q = JobQueue(handler=lambda d: {"handled": d["task"]})
    job_id = q.add_job("job1", {"task": "process_data"})
    q.add_job("job2", {"task": "send_email"})

    q.process_all()
    print(job_id, q.get_result("job1"))
    print(q.get_result("job2"))