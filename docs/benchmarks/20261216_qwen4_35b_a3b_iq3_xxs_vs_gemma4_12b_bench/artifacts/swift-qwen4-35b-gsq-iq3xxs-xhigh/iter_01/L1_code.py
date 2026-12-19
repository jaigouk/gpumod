"""Basic FIFO job queue."""

from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Job:
    __slots__ = ("job_id", "data", "status", "result", "error")

    def __init__(self, job_id: str, data: dict) -> None:
        self.job_id = job_id
        self.data = data
        self.status = JobStatus.PENDING
        self.result: Optional[dict] = None
        self.error: Optional[str] = None

    def __repr__(self) -> str:
        return f"Job(job_id={self.job_id!r}, status={self.status.value!r})"


class JobQueue:
    """In-memory FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler: Callable[[dict], dict] = handler or (lambda data: dict(data))

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"job_id already exists: {job_id!r}")
        self._jobs[job_id] = Job(job_id, data)
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.DONE:
            return None
        return job.result

    def get_status(self, job_id: str) -> JobStatus | None:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id, or None if empty."""
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        job.status = JobStatus.RUNNING
        try:
            job.result = self._handler(job.data)
            job.status = JobStatus.DONE
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED
        return job_id

    def process_all(self) -> int:
        count = 0
        while self._pending:
            self.process_next()
            count += 1
        return count

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs


if __name__ == "__main__":
    q = JobQueue(handler=lambda d: {"processed": d["task"]})
    q.add_job("job1", {"task": "process_data"})
    q.add_job("job2", {"task": "clean_up"})
    q.process_all()
    print(q.get_result("job1"), q.get_result("job2"))