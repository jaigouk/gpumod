"""A minimal FIFO job queue."""

from __future__ import annotations

import uuid
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional


class JobQueue:
    """FIFO queue that stores jobs until they are processed."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    def __init__(self) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Enqueue a job and return its job_id."""
        job_id = job_id or uuid.uuid4().hex
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = {
            "data": dict(data or {}),
            "status": self.PENDING,
            "result": None,
        }
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Result dict for a completed job, else None."""
        job = self._jobs.get(job_id)
        if job is None or job["status"] != self.DONE:
            return None
        return job["result"]

    def get_status(self, job_id: str) -> Optional[str]:
        job = self._jobs.get(job_id)
        return job["status"] if job else None

    # --------------------------------------------------- queue mechanics

    def process(self, handler: Optional[Callable[[dict], Any]] = None) -> Optional[str]:
        """Pop the oldest job, run it, store its result. Returns job_id or None."""
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job["status"] = self.RUNNING
        try:
            result = handler(job["data"]) if handler else dict(job["data"])
            job["result"] = result if isinstance(result, dict) else {"value": result}
            job["status"] = self.DONE
        except Exception as exc:  # noqa: BLE001
            job["result"] = {"error": repr(exc)}
            job["status"] = self.FAILED
        return job_id

    def process_all(self, handler: Optional[Callable[[dict], Any]] = None) -> int:
        count = 0
        while self._pending:
            self.process(handler)
            count += 1
        return count

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._pending)

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self._pending)} total={len(self._jobs)}>"