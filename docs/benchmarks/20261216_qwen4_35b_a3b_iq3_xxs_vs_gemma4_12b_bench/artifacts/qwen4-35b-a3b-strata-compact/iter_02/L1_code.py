"""A minimal FIFO job queue with optional background workers."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


class JobState:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    state: str = JobState.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def as_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "state": self.state,
            "data": dict(self.data),
            "result": dict(self.result) if self.result else None,
            "error": self.error,
        }


class JobQueue:
    """Stores jobs in FIFO order and lets them be processed by a worker.

    Processing can happen in two ways:
      * manually via `process_next()` (synchronous), or
      * automatically by calling `start(num_workers)` to spawn threads.
    """

    def __init__(
        self,
        handler: Optional[Callable[[str, dict], dict]] = None,
        num_workers: int = 0,
        max_size: Optional[int] = None,
    ) -> None:
        self._handler = handler or self._default_handler
        self._max_size = max_size
        self._jobs: Dict[str, Job] = {}
        self._pending: deque[str] = deque()
        self._lock = threading.RLock()
        self._work_ready = threading.Condition(self._lock)
        self._workers: List[threading.Thread] = []
        self._stopping = threading.Event()

        if num_workers:
            self.start(num_workers)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job (FIFO) and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._work_ready:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if self._max_size is not None and len(self._pending) >= self._max_size:
                raise RuntimeError("job queue is full")

            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job_id)
            self._work_ready.notify_all()

        return job_id

    def get_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Return the result dict of a completed job, or None.

        Blocks up to `timeout` seconds (None = don't wait) if the job is
        still pending or running.
        """
        with self._work_ready:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.state == JobState.COMPLETED:
                return dict(job.result) if job.result else None

            if timeout is None:
                return None

            deadline = time.monotonic() + timeout
            while job.state in (JobState.PENDING, JobState.RUNNING):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._work_ready.wait(remaining)
                job = self._jobs.get(job_id)
                if job is None:
                    return None

            return None

    def get_status(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.as_dict() if job else None

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job synchronously. Returns its job_id."""
        with self._work_ready:
            if not self._pending:
                return None
            job_id = self._pending.popleft()

        job = self._jobs.get(job_id)
        if job is None:
            return None

        self._run_job(job)
        return job_id

    def process_all(self) -> int:
        """Process every pending job synchronously. Returns count processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def wait_for_all(self, timeout: Optional[float] = None) -> bool:
        """Wait until no jobs are pending or running. True if drained."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._work_ready:
            while self._pending or self._busy_count():
                if deadline is None:
                    self._work_ready.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._work_ready.wait(remaining)
        return True

    def start(self, num_workers: int = 1) -> None:
        for i in range(num_workers):
            thread = threading.Thread(
                target=self._worker_loop, name=f"job-queue-worker-{i}", daemon=True
            )
            self._workers.append(thread)
            thread.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stopping.set()
        with self._work_ready:
            self._work_ready.notify_all()
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in self._workers:
            if thread.is_alive():
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                thread.join(remaining)
        self._workers.clear()

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def _busy_count(self) -> int:
        with self._lock:
            return sum(
                1
                for job in self._jobs.values()
                if job.state in (JobState.PENDING, JobState.RUNNING)
            )

    def jobs(self) -> List[dict]:
        """Snapshot of all jobs, oldest first."""
        with self._lock:
            return [self._jobs[job_id].as_dict() for job_id in self._jobs]

    def clear(self) -> None:
        with self._work_ready:
            self._pending.clear()
            self._jobs.clear()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _worker_loop(self) -> None:
        while not self._stopping.is_set():
            with self._work_ready:
                while not self._pending and not self._stopping.is_set():
                    self._work_ready.wait()
                if not self._pending:
                    return
                job_id = self._pending.popleft()

            job = self._jobs.get(job_id)
            if job is not None:
                self._run_job(job)

    def _run_job(self, job: Job) -> None:
        with self._lock:
            if job.state in (JobState.COMPLETED, JobState.FAILED):
                return
            job.state = JobState.RUNNING
            job.started_at = time.time()

        try:
            result = self._handler(job.job_id, dict(job.data))
        except Exception as exc:  # noqa: BLE001 - job failures must be isolated
            with self._work_ready:
                job.state = JobState.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
                self._work_ready.notify_all()
        else:
            if not isinstance(result, dict):
                result = {"value": result}
            with self._work_ready:
                job.state = JobState.COMPLETED
                job.result = dict(result)
                job.finished_at = time.time()
                self._work_ready.notify_all()

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {
            "job_id": job_id,
            "status": "completed",
            "echo": data,
            "processed_at": time.time(),
        }

    # ------------------------------------------------------------------ #
    # Context manager / misc
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop(timeout=5)

    def __repr__(self) -> str:
        with self._lock:
            return f"<JobQueue jobs={len(self._jobs)} pending={len(self._pending)}>"


if __name__ == "__main__":
    queue = JobQueue(num_workers=2)
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "sum_numbers", "numbers": [1, 2, 3]})
    queue.add_job(str(uuid.uuid4()), {"task": "noop"})

    queue.wait_for_all(timeout=5)
    print(queue.get_result(job_id))
    print(queue.jobs())
    queue.stop()