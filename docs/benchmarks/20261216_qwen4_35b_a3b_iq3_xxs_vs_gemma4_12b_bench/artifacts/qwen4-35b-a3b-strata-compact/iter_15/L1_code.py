"""A minimal FIFO job queue."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Optional

__all__ = ["JobQueue", "Job", "JobStatus"]


class JobStatus:
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _default_handler(job: "Job") -> dict:
    """Default no-op handler: simply echoes the job payload."""
    return {
        "job_id": job.job_id,
        "data": job.data,
        "status": JobStatus.COMPLETED,
        "processed_at": job.completed_at,
    }


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = JobStatus.QUEUED
    result: Optional[dict] = None
    error: Optional[BaseException] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "data": self.data,
            "status": self.status,
            "result": self.result,
            "error": repr(self.error) if self.error else None,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


class JobQueue:
    """
    FIFO job queue.

    Jobs are stored internally in the order they were added and are
    processed (oldest first) when `process_next()` / `process_all()` are
    called, or automatically by a background worker started with `start()`.
    """

    def __init__(self, handler: Optional[Callable[["Job"], dict]] = None) -> None:
        self._handler = handler or _default_handler
        self._jobs: Dict[str, Job] = {}
        self._pending: Deque[str] = deque()
        self._lock = threading.RLock()
        self._updated = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
            self._updated.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """
        Return the result dict of a completed job.

        Returns None if the job is still queued/running or failed,
        and also None if no job with that id exists.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status != JobStatus.COMPLETED:
                return None
            return dict(job.result) if isinstance(job.result, dict) else None

    def get_job(self, job_id: str) -> Optional[Job]:
        """Return the internal Job object (not a copy) or None."""
        with self._lock:
            return self._jobs.get(job_id)

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job has a terminal state, then return its result."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            while job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                self._updated.wait(timeout)
                if timeout is not None and job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                    return None
            return dict(job.result) if isinstance(job.result, dict) else None

    def process_next(self) -> Optional[str]:
        """Process the oldest queued job. Returns its job_id, or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.status = JobStatus.RUNNING
            job.started_at = time.time()

        try:
            result = self._handler(job)
            if not isinstance(result, dict):
                result = {"value": result}
        except Exception as exc:
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = exc
                job.completed_at = time.time()
                self._updated.notify_all()
            return job_id

        with self._lock:
            job.result = result
            job.status = JobStatus.COMPLETED
            job.completed_at = time.time()
            self._updated.notify_all()
        return job_id

    def process_all(self) -> int:
        """Process every queued job in FIFO order. Returns the number processed."""
        processed = 0
        while self.process_next() is not None:
            processed += 1
        return processed

    def clear(self, completed_only: bool = True) -> int:
        """Drop finished jobs (and/or pending ones). Returns count removed."""
        with self._lock:
            doomed = [
                jid for jid, job in self._jobs.items()
                if job.status not in (JobStatus.QUEUED, JobStatus.RUNNING)
            ] if completed_only else []
            if not completed_only:
                doomed = list(self._jobs)
                self._pending.clear()
            for jid in doomed:
                self._jobs.pop(jid, None)
                self._pending = deque(j for j in self._pending if j != jid)
            return len(doomed)

    # ---------------------------------------------------------- properties

    @property
    def pending(self) -> int:
        return len(self._pending)

    @property
    def size(self) -> int:
        return len(self._jobs)

    def is_empty(self) -> bool:
        return self.pending == 0

    def jobs(self) -> list[dict]:
        with self._lock:
            return [job.to_dict() for job in self._jobs.values()]

    def __len__(self) -> int:
        return self.size

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    def __iter__(self):
        with self._lock:
            return iter(list(self._jobs.values()))

    # -------------------------------------------------- background worker

    def start(self) -> None:
        """Start a daemon thread that continuously drains the queue."""
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._stopping.clear()
            self._worker = threading.Thread(target=self._run, name="job-queue-worker", daemon=True)
            self._worker.start()

    def shutdown(self, wait: bool = True) -> None:
        """Signal the worker thread to stop after finishing current work."""
        self._stopping.set()
        worker, thread = None, None
        with self._lock:
            worker, thread = self._worker, self._worker
            self._worker = None
        if thread and wait and thread.is_alive():
            thread.join()

    def _run(self) -> None:
        while not self._stopping.is_set():
            if self.process_next() is None:
                with self._lock:
                    self._updated.wait(0.05)


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    print(queue.pending, queue.status(job_id))      # 2 queued
    print(queue.get_result(job_id))                 # None (not processed yet)

    queue.process_all()
    print(queue.get_result(job_id))                 # {'job_id': 'job1', ...}
    print(queue.jobs())