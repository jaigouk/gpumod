from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional


class JobQueue:
    """A minimal FIFO job queue.

    Jobs are stored internally in insertion order until they are processed.
    Each job has a unique ``job_id`` and, once completed, a result dict.
    """

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        max_retries: int = 0,
    ) -> None:
        self._pending: Deque[str] = deque()          # FIFO ordering
        self._jobs: Dict[str, Dict[str, Any]] = {}   # job_id -> record
        self._lock = threading.Lock()
        self._counter = itertools.count(1)
        self._handler = handler or (lambda data: {"status": "completed", "data": data})
        self._max_retries = max_retries

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Add a job to the queue and return its unique job_id."""
        data = dict(data or {})

        with self._lock:
            if job_id is None:
                job_id = f"job-{next(self._counter)}"
            elif job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")

            self._jobs[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "pending",
                "result": None,
                "error": None,
                "retries": 0,
                "created_at": time.time(),
                "completed_at": None,
            }
            self._pending.append(job_id)
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if unavailable."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return job["result"]

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id, or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()

        job = self._jobs[job_id]
        try:
            result = self._handler(dict(job["data"]))
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job["retries"] += 1
                if job["retries"] <= self._max_retries:
                    job["status"] = "pending"
                    self._pending.append(job_id)
                else:
                    job["status"] = "failed"
                    job["error"] = repr(exc)
            return job_id

        with self._lock:
            job["result"] = result
            job["status"] = "completed"
            job["completed_at"] = time.time()
        return job_id

    def process_all(self) -> int:
        """Process every pending job. Returns the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def is_completed(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return bool(job and job["status"] == "completed")

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)