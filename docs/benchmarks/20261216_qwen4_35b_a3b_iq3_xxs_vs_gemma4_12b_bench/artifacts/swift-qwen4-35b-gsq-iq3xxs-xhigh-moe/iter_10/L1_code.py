from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    done: bool = False
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    """Simple FIFO job queue with background worker thread."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        background: bool = True,
    ) -> None:
        self._handler: Callable[[Dict[str, Any]], Dict[str, Any]] = handler or self._default_handler
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._lock = threading.Lock()
        self._signal = threading.Condition(self._lock)
        self._closed = False
        self._worker: Optional[threading.Thread] = None
        if background:
            self._worker = threading.Thread(target=self._run, name="job-queue", daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
            self._signal.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or not job.done:
                return None
            return job.result

    def status(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return "missing"
            if job.done:
                return "error" if job.error else "done"
            return "pending" if job_id in self._pending else "running"

    def wait_for_result(self, job_id: str, timeout: float | None = None) -> dict | None:
        with self._signal:
            self._signal.wait_for(
                lambda: job_id in self._jobs and self._jobs[job_id].done, timeout
            )
            return self.get_result(job_id)

    def process_next(self) -> Optional[str]:
        with self._lock:
            job_id = self._pending.popleft() if self._pending else None
        if job_id is not None:
            self._execute(job_id)
        return job_id

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def shutdown(self, timeout: float | None = None) -> None:
        with self._lock:
            self._closed = True
            self._signal.notify_all()
        if self._worker is not None:
            self._worker.join(timeout)

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------- internals

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        task = data.get("task")
        if task is None:
            raise ValueError("job data must contain 'task'")
        return {"task": task, "status": "completed"}

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return
        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            result, error = None, f"{type(exc).__name__}: {exc}"
        else:
            error = None
        with self._signal:
            job.done, job.result, job.error = True, result, error
            self._signal.notify_all()

    def _run(self) -> None:
        while True:
            with self._signal:
                while not self._pending and not self._closed:
                    self._signal.wait()
                if not self._pending:
                    return
                job_id = self._pending.popleft()
            self._execute(job_id)
            with self._lock:
                if self._closed and not self._pending:
                    return