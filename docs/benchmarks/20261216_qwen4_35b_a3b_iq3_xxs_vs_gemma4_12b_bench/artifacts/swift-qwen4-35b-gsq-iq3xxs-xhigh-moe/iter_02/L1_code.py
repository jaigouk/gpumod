from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional
from uuid import uuid4


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = "queued"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    """Minimal FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None):
        self._pending: deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler

    # --- Producer side ---------------------------------------------------
    def add_job(self, job_id: Optional[str] = None, data: Optional[Dict[str, Any]] = None) -> str:
        job_id = job_id or uuid4().hex
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id}")
        self._jobs[job_id] = Job(job_id=job_id, data=data or {})
        self._pending.append(job_id)
        return job_id

    # --- Consumer side ---------------------------------------------------
    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        return job.result if job and job.status == "done" else None

    def process_next(self) -> Optional[str]:
        while self._pending:
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job.status = "running"
            try:
                job.result = self._handler(job.data) if self._handler else {"job_id": job_id, "status": "ok"}
                job.status = "done"
            except Exception as exc:  # noqa: BLE001
                job.error = str(exc)
                job.status = "failed"
            return job_id
        return None

    def process_all(self) -> int:
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    # --- Introspection ---------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._pending)

    def status(self, job_id: str) -> Optional[str]:
        job = self._jobs.get(job_id)
        return job.status if job else None