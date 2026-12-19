from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional

Handler = Callable[[Dict[str, Any]], Dict[str, Any]]


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "data": self.data,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
        }


def _default_handler(job: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "ok", "echo": job}


class JobQueue:
    def __init__(self, handler: Optional[Handler] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._queue: Deque[str] = deque()
        self._lock = threading.RLock()
        self._default_handler: Handler = handler or _default_handler
        self._handlers: Dict[str, Handler] = {}

    # ---------- public API ----------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._queue.append(job_id)
            return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else None

    def register_handler(self, task: str, handler: Handler) -> None:
        with self._lock:
            self._handlers[task] = handler

    def process_next(self) -> Optional[Job]:
        with self._lock:
            if not self._queue:
                return None
            job = self._jobs[self._queue.popleft()]
            return self._run(job)

    def process_all(self) -> int:
        processed = 0
        while self.process_next() is not None:
            processed += 1
        return processed

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.as_dict() if job else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    # ---------- internals ----------

    def _handler_for(self, job: Job) -> Handler:
        return self._handlers.get(job.data.get("task"), self._default_handler)

    def _run(self, job: Job) -> Job:
        job.status = JobStatus.RUNNING
        try:
            job.result = self._handler_for(job)(job.data)
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED
        return job


if __name__ == "__main__":
    q = JobQueue()
    q.register_handler("process_data", lambda d: {"records": d.get("count", 0) * 2})
    q.add_job("job1", {"task": "process_data", "count": 21})
    q.add_job("job2", {"task": "other", "count": 1})
    q.process_all()
    print(q.get_result("job1"))
    print(q.get_result("job2"))
    print(q.get_result("missing"))