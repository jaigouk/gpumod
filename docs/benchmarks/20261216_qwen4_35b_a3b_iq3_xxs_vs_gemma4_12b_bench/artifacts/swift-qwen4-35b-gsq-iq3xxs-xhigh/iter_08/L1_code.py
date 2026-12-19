"""A minimal FIFO job queue."""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = "pending"          # pending | running | completed | failed
    result: Optional[dict] = None
    error: Optional[str] = None


class JobQueue:
    """
    Thread-safe FIFO job queue.

    Jobs are stored internally until processed. add_job() registers a job and
    returns its (guaranteed unique) id; process_next()/process_all() run pending
    jobs through the handler; get_result() retrieves the outcome of a finished job.
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._handler = handler

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Add a job to the queue and return its unique job_id."""
        data = dict(data or {})
        with self._lock:
            if not job_id or job_id in self._jobs:
                job_id = self._unique_id(job_id)
            self._jobs[job_id] = Job(job_id=job_id, data=data)
            self._pending.append(self._jobs[job_id])
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
        return job.result if job and job.status == "completed" else None

    def process_next(self) -> Optional[Job]:
        """Process the oldest pending job; returns it (or None if queue empty)."""
        with self._lock:
            job = self._pending.popleft() if self._pending else None
        return self._run(job) if job else None

    def process_all(self) -> List[Job]:
        """Drain the queue in FIFO order."""
        processed: List[Job] = []
        while True:
            job = self.process_next()
            if job is None:
                break
            processed.append(job)
        return processed

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
        return job.status if job else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _run(self, job: Job) -> Optional[Job]:
        if job.status != "pending":
            return job
        with self._lock:
            job.status = "running"
        try:
            result = self._handler(job.data) if self._handler else {"status": "ok"}
            with self._lock:
                job.result = result if isinstance(result, dict) else {"result": result}
                job.status = "completed"
        except Exception as exc:                      # noqa: BLE001
            with self._lock:
                job.error = str(exc)
                job.status = "failed"
        return job

    def _unique_id(self, base: Optional[str]) -> str:
        candidate = f"{base}-{uuid.uuid4().hex[:8]}" if base else uuid.uuid4().hex
        while candidate in self._jobs:
            candidate = uuid.uuid4().hex
        return candidate


if __name__ == "__main__":
    queue = JobQueue(handler=lambda d: {"task": d["task"], "done": True})
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    print(job_id, queue.get_result(job_id))