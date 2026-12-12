from __future__ import annotations

import queue
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobQueue:
    """A minimal FIFO job queue with in-memory job storage."""

    def __init__(self, handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        self._handler: Callable[[Dict[str, Any]], Dict[str, Any]] = handler or self._default_handler
        self._jobs: Dict[str, Job] = {}
        self._order: "queue.Queue[str]" = queue.Queue()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
        self._order.put(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.COMPLETED:
            return None
        return job.result

    # ------------------------------------------------------------------ #
    def process_next(self) -> Optional[str]:
        """Pop the oldest pending job, run it, and store its result."""
        if self._order.empty():
            return None

        job_id = self._order.get()
        job = self._jobs.get(job_id)
        if job is None:
            return None

        job.status = JobStatus.PROCESSING
        try:
            job.result = self._handler(job.data)
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = str(exc)
            job.status = JobStatus.FAILED
        return job_id

    def process_all(self) -> Dict[str, str]:
        """Process every queued job. Returns {job_id: status_value}."""
        return {job_id: self._jobs[job_id].status.value
                for job_id in (self.process_next() for _ in range(len(self._jobs)))
                if job_id is not None}

    # ------------------------------------------------------------------ #
    def get_status(self, job_id: str) -> Optional[str]:
        job = self._jobs.get(job_id)
        return job.status.value if job else None

    def is_empty(self) -> bool:
        return self._order.empty()

    def size(self) -> int:
        return len(self._jobs)

    def pending_count(self) -> int:
        return self._order.qsize()

    def clear(self) -> None:
        self._jobs.clear()
        while not self._order.empty():
            self._order.get_nowait()

    def __len__(self) -> int:
        return len(self._jobs)

    def __repr__(self) -> str:
        return f"<JobQueue total={len(self._jobs)} pending={self.pending_count()}>"


if __name__ == "__main__":
    q = JobQueue()
    jid = q.add_job("job1", {"task": "process_data"})
    q.add_job("job2", {"task": "summarize"})

    print(q.get_result(jid))       # None -> not processed yet

    q.process_all()
    print(q.get_result(jid))       # {'status': 'completed', 'data': {...}}
    print(q.get_status("job2"))    # 'completed'