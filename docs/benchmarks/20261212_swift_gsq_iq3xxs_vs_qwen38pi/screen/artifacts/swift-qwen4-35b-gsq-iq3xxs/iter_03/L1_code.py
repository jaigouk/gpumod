"""A minimal, thread-safe FIFO job queue."""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Dict, Optional


class DuplicateJobError(ValueError):
    """Raised when a job_id is added more than once."""


class JobQueue:
    def __init__(self) -> None:
        self._pending: deque[str] = deque()          # FIFO order of job_ids
        self._payloads: Dict[str, dict] = {}         # job_id -> input data
        self._results: Dict[str, dict] = {}          # job_id -> result (only when done)
        self._lock = threading.RLock()
        self._handlers: Dict[str, Callable[[dict], dict]] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._payloads:
                raise DuplicateJobError(f"duplicate job_id: {job_id!r}")
            self._payloads[job_id] = dict(data)
            self._pending.append(job_id)
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Result of a completed job, or None if pending/unknown."""
        with self._lock:
            return self._results.get(job_id)

    def register_handler(self, name: str, handler: Callable[[dict], dict]) -> None:
        """Map a payload 'task' name to a callable that returns a result dict."""
        self._handlers[name] = handler

    def process_job(self, job_id: Optional[str] = None) -> dict:
        """Run the next job in FIFO order, or a specific job, and return its result."""
        with self._lock:
            if job_id is None:
                if not self._pending:
                    raise IndexError("queue is empty")
                job_id = self._pending.popleft()
            elif job_id not in self._payloads:
                raise KeyError(f"unknown job_id: {job_id!r}")
            else:
                self._pending.remove(job_id)
            payload = self._payloads[job_id]
            self._results[job_id] = self._run(job_id, payload)
            return self._results[job_id]

    def process_all(self) -> Dict[str, dict]:
        with self._lock:
            while self._pending:
                self.process_job()
            return dict(self._results)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def is_done(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._results

    def is_pending(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._payloads and job_id not in self._results

    def peek(self) -> Optional[str]:
        with self._lock:
            return self._pending[0] if self._pending else None

    def pending_jobs(self) -> list[str]:
        with self._lock:
            return list(self._pending)

    def __len__(self) -> int:
        return len(self._payloads)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._payloads

    def __repr__(self) -> str:
        return (
            f"<JobQueue pending={len(self._pending)} "
            f"done={len(self._results)} total={len(self._payloads)}>"
        )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _run(self, job_id: str, payload: dict) -> dict:
        handler = self._handlers.get(payload.get("task"))
        if handler is None:
            return {"status": "completed", "job_id": job_id, "data": payload}
        return handler(payload)