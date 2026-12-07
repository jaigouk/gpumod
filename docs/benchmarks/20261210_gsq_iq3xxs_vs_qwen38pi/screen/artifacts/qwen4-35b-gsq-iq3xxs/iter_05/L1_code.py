from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None


class JobQueue:
    """Simple in-memory FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: deque[str] = deque()
        self._jobs: dict[str, Job] = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if unknown/unfinished."""
        job = self._jobs.get(job_id)
        return job.result if job and job.status is JobStatus.COMPLETED else None

    # --------------------------------------------------- inspection helpers

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------ execution

    def process_next(self, handler: Optional[Callable[[dict], dict]] = None) -> Optional[Job]:
        """Process the oldest pending job. Returns the job, or None if empty."""
        handler = handler or self._handler
        if not self._pending:
            return None
        if handler is None:
            raise RuntimeError("No handler supplied for processing.")

        job = self._jobs[self._pending.popleft()]
        job.status = JobStatus.RUNNING
        try:
            job.result = handler(dict(job.data))
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = str(exc)
            job.status = JobStatus.FAILED
        return job

    def process_all(self, handler: Optional[Callable[[dict], dict]] = None) -> dict[str, Job]:
        processed: dict[str, Job] = {}
        job = self.process_next(handler)
        while job is not None:
            processed[job.job_id] = job
            job = self.process_next(handler)
        return processed

    def mark_completed(self, job_id: str, result: dict) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        job.result = dict(result)
        job.status = JobStatus.COMPLETED

    @staticmethod
    def default_handler(data: dict) -> dict:
        return {"job_data": dict(data), "status": "ok"}

    _handler: Optional[Callable[[dict], dict]] = None


if __name__ == "__main__":
    queue = JobQueue()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    print(queue.get_result("job1"))  # None - not processed yet

    queue.process_all()               # FIFO: job1 then job2

    print(queue.get_result(job_id))   # {'job_data': {...}, 'status': 'ok'}
    print(queue.get_status("job2"))   # JobStatus.COMPLETED