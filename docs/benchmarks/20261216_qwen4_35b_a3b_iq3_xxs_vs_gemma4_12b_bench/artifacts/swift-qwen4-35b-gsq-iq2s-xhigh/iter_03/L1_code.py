from __future__ import annotations

import queue as _queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


class JobStatus(Enum):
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
    done: threading.Event = field(default_factory=threading.Event)


class JobQueue:
    """Minimal FIFO job queue backed by worker threads."""

    def __init__(
        self,
        handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = None,
        workers: int = 1,
        daemon: bool = True,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: "_queue.Queue[str]" = _queue.Queue()
        self._lock = threading.Lock()
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = dict(handlers or {})
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._worker, name=f"job-worker-{i}", daemon=daemon)
            for i in range(max(1, workers))
        ]
        for t in self._threads:
            t.start()

    # ---------------------------------------------------------------- public

    def add_job(self, job_id: str, data: Dict[str, Any]) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data or {}))
            self._order.put(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.COMPLETED:
            return None
        return job.result

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        job = self._jobs.get(job_id)
        return job.error if job else None

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[Job]:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if not job.done.wait(timeout):
            return None
        return job

    def register_handler(self, name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self._handlers[name] = fn

    def shutdown(self, wait: bool = True) -> None:
        self._stop.set()
        if wait:
            for t in self._threads:
                t.join(timeout=5)

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    def __len__(self) -> int:
        return len(self._jobs)

    # ---------------------------------------------------------------- private

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"task": data.get("task"), "status": "completed", "data": data}

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._order.get(timeout=0.05)
            except _queue.Empty:
                continue
            job = self._jobs.get(job_id)
            if job is None:
                continue
            job.status = JobStatus.RUNNING
            try:
                fn = self._handlers.get(job.data.get("task"), self._default_handler)
                job.result = fn(job.data)
                job.status = JobStatus.COMPLETED
            except Exception as exc:  # noqa: BLE001
                job.error = repr(exc)
                job.status = JobStatus.FAILED
            finally:
                job.done.set()


if __name__ == "__main__":
    def double(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"sum": sum(data["numbers"])}

    with JobQueue(handlers={"double": double}) as q:
        q.add_job("job1", {"task": "double", "numbers": [1, 2, 3]})
        q.add_job("job2", {"task": "unknown", "value": 42})
        print(q.wait("job1").result, q.get_result("job1"))
        print(q.get_result("job2"))