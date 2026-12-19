from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from enum import Enum
from typing import Callable, Dict, Optional


class JobState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Job:
    __slots__ = ("job_id", "data", "state", "result", "error", "created_at")

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.state = JobState.PENDING
        self.result: Optional[dict] = None
        self.error: Optional[Exception] = None
        self.created_at = time.time()

    def __repr__(self) -> str:
        return f"<Job {self.job_id!r} state={self.state.value}>"


Handler = Callable[[dict], dict]


def default_handler(data: dict) -> dict:
    return {"status": "ok", "echo": data}


class JobQueue:
    """Simple FIFO job queue with a background worker thread."""

    def __init__(
        self,
        handler: Optional[Handler] = None,
        auto_start: bool = True,
    ):
        self._pending: deque = deque()
        self._jobs: Dict[str, Job] = {}
        self._cond = threading.Condition()
        self._shutdown = threading.Event()
        self._handler: Handler = handler or default_handler
        self._worker: Optional[threading.Thread] = None

        if auto_start:
            self._worker = threading.Thread(
                target=self._worker_loop, name="job-queue-worker", daemon=True
            )
            self._worker.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._cond:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = Job(job_id, dict(data))
            self._pending.append(job_id)
            self._cond.notify_all()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None or job.state is not JobState.COMPLETED:
                return None
            return job.result

    def wait_for_result(
        self, job_id: str, timeout: Optional[float] = None
    ) -> Optional[dict]:
        """Block until the job completes and return its result (or None)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.state in (JobState.COMPLETED, JobState.FAILED):
                    return job.result
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self._cond.wait(remaining):
                        return None

    def job_state(self, job_id: str) -> Optional[JobState]:
        with self._cond:
            job = self._jobs.get(job_id)
            return job.state if job else None

    def process_next(self) -> Optional[str]:
        """Process one job synchronously; returns the job_id processed."""
        with self._cond:
            if not self._pending:
                return None
            job = self._jobs[self._pending.popleft()]
            job.state = JobState.RUNNING
        self._execute(job)
        return job.job_id

    def process_all(self) -> int:
        """Drain the queue synchronously; returns number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def shutdown(self, wait: bool = True, timeout: float = 5.0) -> None:
        self._shutdown.set()
        with self._cond:
            self._cond.notify_all()
        if wait and self._worker is not None:
            self._worker.join(timeout)

    def __len__(self) -> int:
        with self._cond:
            return len(self._jobs)

    def pending_count(self) -> int:
        with self._cond:
            return len(self._pending)

    # ------------------------------------------------------------- internal

    def _next_job(self) -> Optional[Job]:
        with self._cond:
            while not self._pending and not self._shutdown.is_set():
                self._cond.wait(0.5)
            if not self._pending:
                return None
            job = self._jobs[self._pending.popleft()]
            job.state = JobState.RUNNING
            return job

    def _execute(self, job: Job) -> None:
        try:
            result = self._handler(job.data)
        except Exception as exc:  # noqa: BLE001
            with self._cond:
                job.error = exc
                job.state = JobState.FAILED
                self._cond.notify_all()
            return
        with self._cond:
            job.result = result
            job.state = JobState.COMPLETED
            self._cond.notify_all()

    def _worker_loop(self) -> None:
        while not self._shutdown.is_set():
            job = self._next_job()
            if job is None:
                continue
            self._execute(job)


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    print(job_id)
    print(queue.wait_for_result(job_id, timeout=5))
    queue.shutdown()