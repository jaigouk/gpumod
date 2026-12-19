"""A minimal FIFO job queue with a background worker thread."""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Dict, Optional


class JobQueue:
    """Simple job queue: jobs are stored internally and processed FIFO."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(
        self,
        processor: Optional[Callable[[dict], dict]] = None,
        auto_start: bool = True,
    ) -> None:
        self._processor: Callable[[dict], dict] = processor or self._default_processor
        self._jobs: Dict[str, dict] = {}          # job_id -> job record
        self._pending: deque = deque()            # FIFO order of pending job_ids
        self._lock = threading.RLock()
        self._work = threading.Condition(self._lock)
        self._done = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._closed = False
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _default_processor(data: dict) -> dict:
        """Default handler: echo the payload back as the job result."""
        return {"status": "ok", "data": dict(data)}

    def set_processor(self, processor: Callable[[dict], dict]) -> None:
        with self._lock:
            self._processor = processor

    def start(self) -> None:
        with self._lock:
            if self._running or self._worker is not None:
                return
            self._running = True
            self._closed = False
            self._worker = threading.Thread(
                target=self._process_loop, name="JobQueueWorker", daemon=True
            )
            self._worker.start()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._work.notify_all()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join()
        self._worker = None
        self._running = False

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ----------------------------------------------------------------- producer

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": dict(data),
                "status": self.PENDING,
                "result": None,
                "error": None,
            }
            self._pending.append(job_id)
            self._work.notify_all()
        return job_id

    # ---------------------------------------------------------------- consumer

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready/unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != self.COMPLETED:
                return None
            result = job["result"]
            return dict(result) if isinstance(result, dict) else result

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["error"] if job else None

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes, then return its result (or None on failure)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            self._done.wait_for(
                lambda: job["status"] in (self.COMPLETED, self.FAILED), timeout
            )
            if job["status"] != self.COMPLETED:
                return None
            result = job["result"]
            return dict(result) if isinstance(result, dict) else result

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def size(self) -> int:
        with self._lock:
            return len(self._jobs)

    def drain(self, timeout: Optional[float] = None) -> None:
        """Block until every job currently queued has been processed."""
        with self._lock:
            self._done.wait_for(
                lambda: not any(
                    job["status"] in (self.PENDING, self.RUNNING)
                    for job in self._jobs.values()
                ),
                timeout,
            )

    # ------------------------------------------------------------------ worker

    def _process_loop(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._closed:
                    self._work.wait()
                if self._closed and not self._pending:
                    return
                job_id = self._pending.popleft()
                job = self._jobs.get(job_id)
                if job is None:
                    continue
                job["status"] = self.RUNNING
                processor = self._processor

            try:
                result = processor(job["data"])
            except Exception as exc:  # keep the queue alive on job failure
                with self._lock:
                    job["status"] = self.FAILED
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["result"] = None
                    self._done.notify_all()
            else:
                with self._lock:
                    job["status"] = self.COMPLETED
                    job["result"] = result
                    self._done.notify_all()


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.drain()
    print(job_id, queue.get_result(job_id))