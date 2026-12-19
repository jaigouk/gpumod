from __future__ import annotations

import threading
from collections import deque
from typing import Any, Callable, Dict, Optional


class JobQueue:
    """Minimal FIFO job queue: jobs are stored until processed."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        autostart: bool = False,
    ) -> None:
        self._handler: Callable[[dict], dict] = handler or self._default_handler
        self._pending: deque[str] = deque()
        self._jobs: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._work = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None
        self._closed = False
        if autostart:
            self.start()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    # ---------- public API ----------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {"data": data, "status": "pending", "result": None}
            self._pending.append(job_id)
            self._work.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return job["result"]

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else job["status"]

    def process_pending(self) -> list[str]:
        """Process all currently queued jobs, in FIFO order."""
        done: list[str] = []
        while self._pending:
            with self._lock:
                job_id = self._pending.popleft()
            self._execute(job_id)
            done.append(job_id)
        return done

    def process_next(self, timeout: Optional[float] = None) -> Optional[str]:
        """Wait for and process one job; returns its job_id (None on timeout/close)."""
        with self._lock:
            if not self._pending:
                self._work.wait(timeout)
            if not self._pending:
                return None
            job_id = self._pending.popleft()
        self._execute(job_id)
        return job_id

    def start(self) -> None:
        with self._lock:
            if self._worker is not None:
                return
            self._closed = False
            self._worker = threading.Thread(target=self._run, name="job-queue", daemon=True)
            self._worker.start()

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            self._work.notify_all()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout=5)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ---------- internals ----------

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._closed and not self._pending:
                    return
                if self._pending:
                    job_id = self._pending.popleft()
                else:
                    self._work.wait()
                    if self._closed and not self._pending:
                        return
                    continue
            self._execute(job_id)

    def _execute(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "pending":
                return None
            job["status"] = "running"
            data = job["data"]
        try:
            result = self._handler(data)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._jobs[job_id].update(status="failed", result={"status": "failed", "error": repr(exc)})
            return None
        with self._lock:
            self._jobs[job_id].update(
                status="completed",
                result=result if isinstance(result, dict) else {"status": "completed", "result": result},
            )
        return job_id