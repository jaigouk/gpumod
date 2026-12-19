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
    status: str = "pending"          # pending | running | completed | failed
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


Handler = Callable[[Dict[str, Any]], Dict[str, Any]]


class JobQueue:
    """FIFO job queue storing jobs until they are processed."""

    def __init__(self, handler: Optional[Handler] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._handler = handler
        self._lock = threading.RLock()
        self._done = threading.Event()

    # ------------------------------------------------------------------ add
    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
        self._done.clear()
        return job_id

    def add_job_auto(self, data: dict) -> str:
        """Convenience: enqueue with a generated unique id."""
        return self.add_job(uuid.uuid4().hex, data)

    # -------------------------------------------------------------- results
    def get_result(self, job_id: str) -> dict | None:
        """Result of a completed job; None if pending/running/failed/unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "completed":
                return None
            return dict(job.result or {})

    def get_status(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else "unknown"

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job.job_id,
                "data": dict(job.data),
                "status": job.status,
                "result": dict(job.result) if job.result is not None else None,
                "error": job.error,
            }

    # ------------------------------------------------------------- querying
    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def peek(self) -> Optional[dict]:
        """Next job to be processed (FIFO), without removing it."""
        with self._lock:
            if not self._pending:
                return None
            job = self._jobs[self._pending[0]]
            return {"job_id": job.job_id, "data": dict(job.data)}

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()
            self._jobs.clear()
        self._done.set()

    # ----------------------------------------------------------- processing
    def set_handler(self, handler: Handler) -> None:
        self._handler = handler

    def process_next(self, handler: Optional[Handler] = None) -> Optional[str]:
        """Process one job in FIFO order; returns job_id or None if empty."""
        handler = handler or self._handler
        if handler is None:
            raise RuntimeError("no handler configured")
        with self._lock:
            if not self._pending:
                self._done.set()
                return None
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job.status = "running"
        try:
            job.result = handler(job.data)
            job.status = "completed"
        except Exception as exc:                       # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"
        return job_id

    def process_all(self, handler: Optional[Handler] = None) -> Dict[str, str]:
        statuses: Dict[str, str] = {}
        while self.pending:
            job_id = self.process_next(handler)
            if job_id is None:
                break
            statuses[job_id] = self.get_status(job_id)
        return statuses