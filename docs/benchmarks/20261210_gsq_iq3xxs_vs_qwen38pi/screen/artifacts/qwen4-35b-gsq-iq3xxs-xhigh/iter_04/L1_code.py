from __future__ import annotations

import threading
import uuid
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional


class JobQueue:
    """A minimal FIFO job queue.

    Jobs are stored internally in insertion order and processed
    first-in-first-out. Results are only available once a job has
    finished processing.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, handler: Optional[Callable[[dict], Any]] = None) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._pending: Deque[str] = deque()
        self._lock = threading.RLock()
        self._handler = handler

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Add a job to the back of the queue and return its job_id."""
        job_id = job_id if job_id is not None else uuid.uuid4().hex
        payload = dict(data or {})

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": payload,
                "status": self.PENDING,
                "result": None,
                "error": None,
            }
            self._pending.append(job_id)

        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != self.COMPLETED:
                return None
            return dict(job["result"] or {})

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #
    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            self._jobs[job_id]["status"] = self.RUNNING

        try:
            result = (
                self._handler(self._jobs[job_id]["data"])
                if self._handler is not None
                else {"status": self.COMPLETED, "job_id": job_id}
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = self.FAILED
                job["error"] = f"{type(exc).__name__}: {exc}"
            return job_id

        with self._lock:
            job = self._jobs[job_id]
            job["status"] = self.COMPLETED
            job["result"] = result if isinstance(result, dict) else {"value": result}
        return job_id

    def process_all(self) -> int:
        """Process every pending job. Returns the number processed."""
        processed = 0
        while self.process_next() is not None:
            processed += 1
        return processed

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["error"] if job else None

    def pending_ids(self) -> list:
        with self._lock:
            return list(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue pending={len(self._pending)} total={len(self._jobs)}>"


if __name__ == "__main__":
    def handler(data: dict) -> dict:
        return {"status": "completed", "echo": data}

    queue = JobQueue(handler=handler)

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job(None, {"task": "process_more"})

    print(queue.get_result(job_id))  # None -> not processed yet
    queue.process_all()
    print(queue.get_result(job_id))  # {"status": "completed", "echo": {...}}
    print(queue)