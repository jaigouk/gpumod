from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional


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
    completed: threading.Event = threading.Event()


class JobQueue:
    """A minimal FIFO job queue with background workers."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        max_workers: int = 4,
        auto_start: bool = True,
    ):
        self._handler = handler or self._default_handler
        self._max_workers = max_workers

        self._jobs: Dict[str, Job] = {}
        self._pending: deque = deque()          # FIFO of job_ids
        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._in_flight = 0
        self._idle = threading.Event()
        self._idle.set()

        self._workers: list = []
        self._closed = False

        if auto_start:
            self.start()

    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Spin up worker threads (no-op if already started)."""
        with self._lock:
            if self._workers or self._closed:
                return
            for i in range(self._max_workers):
                t = threading.Thread(target=self._worker, name=f"job-worker-{i}", daemon=True)
                t.start()
                self._workers.append(t)

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job_id)
            self._in_flight += 1
            self._idle.clear()
            self._work_available.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, or None if not ready."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.status != JobStatus.COMPLETED:
            return None
        return dict(job.result) if isinstance(job.result, dict) else job.result

    def get_job(self, job_id: str) -> Optional[Job]:
        """Return the Job record (status / result / error)."""
        return self._jobs.get(job_id)

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes, then return its result (or None if it failed)."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        finished = job.completed.wait(timeout)
        if not finished or job.status != JobStatus.COMPLETED:
            return None
        return dict(job.result) if isinstance(job.result, dict) else job.result

    def wait_for_idle(self, timeout: Optional[float] = None) -> bool:
        """Block until all queued/in-flight jobs have been processed."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self._pending == deque() and self._in_flight == 0:
                    return True
                remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            self._idle.wait(0.05)

    def process_pending(self) -> None:
        """Synchronously drain the queue (useful with auto_start=False / tests)."""
        while True:
            with self._lock:
                if not self._pending:
                    return
                job = self._jobs[self._pending.popleft()]
                job.status = JobStatus.RUNNING
            self._run(job)

    def shutdown(self, wait: bool = True, timeout: Optional[float] = None) -> None:
        """Stop accepting new work; drain in-flight jobs if wait=True."""
        with self._lock:
            self._closed = True
            self._work_available.notify_all()
        if wait:
            self.wait_for_idle(timeout)
        for t in self._workers:
            t.join(timeout)
        self._workers.clear()

    # ------------------------------------------------------------- internals

    def _worker(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._closed:
                    self._work_available.wait()
                if not self._pending and self._closed:
                    return
                job = self._jobs[self._pending.popleft()]
                job.status = JobStatus.RUNNING
            self._run(job)

    def _run(self, job: Job) -> None:
        try:
            job.result = self._handler(job.data)
            job.status = JobStatus.COMPLETED
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED
        finally:
            job.completed.set()
            with self._lock:
                self._in_flight -= 1
                if self._in_flight == 0:
                    self._idle.set()
                self._work_available.notify()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": data}

    # ---------------------------------------------------------- introspection

    @property
    def size(self) -> int:
        return len(self._jobs)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        return len(self._jobs)


if __name__ == "__main__":
    queue = JobQueue()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    print(queue.wait_for_idle(timeout=5))
    print(job_id, queue.get_result(job_id))
    print(queue.get_result("job2"))
    queue.shutdown()