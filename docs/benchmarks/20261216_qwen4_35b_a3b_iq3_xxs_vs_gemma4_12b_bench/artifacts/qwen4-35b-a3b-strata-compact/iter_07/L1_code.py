from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Dict, Optional

PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"


class JobQueue:
    """A simple FIFO job queue with background workers."""

    def __init__(
        self,
        handler: Optional[Callable[[str, dict], dict]] = None,
        num_workers: int = 1,
        poll_interval: float = 0.05,
        auto_start: bool = True,
    ) -> None:
        self._queue: deque = deque()
        self._results: Dict[str, dict] = {}
        self._statuses: Dict[str, str] = {}
        self._payloads: Dict[str, dict] = {}

        self._handler = handler or self._default_handler
        self._poll_interval = poll_interval

        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._shutdown = False

        self._workers = [
            threading.Thread(
                target=self._worker_loop,
                args=(i,),
                daemon=True,
                name=f"job-queue-worker-{i}",
            )
            for i in range(max(0, num_workers))
        ]

        if auto_start:
            self.start()

    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._statuses or job_id in self._results:
                raise ValueError(f"job_id already exists: {job_id!r}")

            self._payloads[job_id] = dict(data)
            self._statuses[job_id] = PENDING
            self._queue.append(job_id)
            self._work_available.notify_all()

        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready/unknown."""
        with self._lock:
            return self._results.get(job_id)

    # ------------------------------------------------------------------ #
    # Introspection helpers

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            return self._statuses.get(job_id)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_finished(self, job_id: str) -> bool:
        with self._lock:
            return self._statuses.get(job_id) in (COMPLETED, FAILED)

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes; return its result or None on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while job_id in self._statuses and self._statuses[job_id] not in (
                COMPLETED,
                FAILED,
            ):
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._work_available.wait(remaining)
            return self._results.get(job_id)

    def process_all(self) -> None:
        """Synchronously drain the queue (use when not running workers)."""
        while True:
            job_id = self._next_job()
            if job_id is None:
                return
            self._execute(job_id)

    def process_next(self) -> Optional[str]:
        """Process exactly one job; return its job_id or None if empty."""
        job_id = self._next_job()
        if job_id is None:
            return None
        self._execute(job_id)
        return job_id

    # ------------------------------------------------------------------ #
    # Lifecycle

    def start(self) -> None:
        with self._lock:
            self._shutdown = False
        for worker in self._workers:
            if not worker.is_alive():
                worker.start()

    def stop(self, wait: bool = True, timeout: float = 1.0) -> None:
        with self._lock:
            self._shutdown = True
            self._work_available.notify_all()
        if wait:
            for worker in self._workers:
                worker.join(timeout)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # Internals

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "ok", "echo": dict(data)}

    def _next_job(self) -> Optional[str]:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _execute(self, job_id: str) -> None:
        with self._lock:
            self._statuses[job_id] = RUNNING
            payload = self._payloads.get(job_id, {})

        try:
            result = self._handler(job_id, dict(payload))
            if not isinstance(result, dict):
                raise TypeError(f"handler must return a dict, got {type(result).__name__}")
            with self._lock:
                self._results[job_id] = result
                self._statuses[job_id] = COMPLETED
                self._work_available.notify_all()
        except Exception as exc:  # keep the worker alive
            with self._lock:
                self._statuses[job_id] = FAILED
                self._results[job_id] = {"job_id": job_id, "error": repr(exc)}
                self._work_available.notify_all()

    def _worker_loop(self, _index: int) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._shutdown:
                    self._work_available.wait(self._poll_interval)
                if self._shutdown and not self._queue:
                    return
                job_id = self._queue.popleft() if self._queue else None

            if job_id is None:
                continue

            self._execute(job_id)

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue pending={len(self._queue)} done={len(self._results)}>"


if __name__ == "__main__":
    queue = JobQueue(num_workers=2, auto_start=True)

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    print(queue.wait_for(job_id))          # {"job_id": "job1", "status": "ok", "echo": {...}}
    print(queue.get_result(job_id))
    print(queue.get_result("job2"))
    print(queue.status("job1"), queue.pending_count())

    queue.stop()