from __future__ import annotations

import threading
from collections import deque
from typing import Any, Callable, Dict, Optional

PENDING = "pending"
PROCESSING = "processing"
COMPLETED = "completed"
FAILED = "failed"


class JobQueue:
    """Minimal FIFO job queue with background worker (or manual draining)."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        autostart: bool = True,
    ) -> None:
        self._jobs: Dict[str, dict] = {}
        self._order: deque[str] = deque()
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._closed = False
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self.start_worker()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "data": data}

    def start_worker(self) -> None:
        with self._lock:
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._worker_loop, name="job-queue-worker", daemon=True
                )
                self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": dict(data),
                "state": PENDING,
                "result": None,
                "error": None,
            }
            self._order.append(job_id)
            self._condition.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["state"] == COMPLETED:
                return dict(job["result"]) if job["result"] is not None else {"status": "ok"}
            return None

    def get_state(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["state"] if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["error"] if job else None

    def process_next(self) -> Optional[str]:
        """Synchronously process the next queued job; returns job_id or None."""
        with self._condition:
            if not self._order:
                return None
            job_id = self._order.popleft()
            job = self._jobs[job_id]
            job["state"] = PROCESSING
        self._execute(job)
        return job_id

    def drain(self) -> None:
        """Process all currently queued jobs (no new work)."""
        while self.process_next() is not None:
            pass

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        with self._condition:
            deadline = None if timeout is None else _now() + timeout
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job["state"] in (COMPLETED, FAILED):
                    return dict(job["result"]) if job["result"] is not None else None
                remaining = None if deadline is None else deadline - _now()
                if remaining is not None and remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def shutdown(self, wait: bool = True) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if wait and self._worker is not None:
            self._worker.join()
            self._worker = None

    def _execute(self, job: dict) -> None:
        try:
            job["result"] = self._handler(job["data"])
            job["state"] = COMPLETED
        except Exception as exc:  # noqa: BLE001
            job["result"] = None
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["state"] = FAILED
        with self._condition:
            self._condition.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self._order and not self._closed:
                    self._condition.wait()
                if not self._order:
                    return
                job = self._jobs[self._order.popleft()]
                job["state"] = PROCESSING
            self._execute(job)

    def __len__(self) -> int:
        return len(self._jobs)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._order)


def _now() -> float:
    import time

    return time.monotonic()