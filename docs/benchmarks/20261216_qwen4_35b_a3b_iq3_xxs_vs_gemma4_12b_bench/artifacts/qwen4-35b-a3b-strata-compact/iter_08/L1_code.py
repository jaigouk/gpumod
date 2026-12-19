"""Basic FIFO job queue."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


class JobState:
    """Enumeration of job lifecycle states."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    """Internal representation of a queued job."""

    job_id: str
    data: dict
    state: str = JobState.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


class JobQueue:
    """
    A simple FIFO job queue.

    Jobs are stored internally in insertion order and processed by worker
    threads (or synchronously via `process_pending()`).
    """

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        workers: int = 1,
        autostart: bool = False,
    ) -> None:
        self._handler = handler or self._default_handler
        self._jobs: Dict[str, Job] = {}
        self._pending: deque = deque()
        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._threads: list = []
        self._worker_count = max(1, workers)
        self._stopping = False
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return the (unique) job id it was stored under."""
        unique_id = self._unique_id(job_id)
        job = Job(job_id=unique_id, data=dict(data))

        with self._work_available:
            self._jobs[unique_id] = job
            self._pending.append(unique_id)
            self._work_available.notify_all()

        return unique_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, or None if unavailable."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return dict(job.result) if job.state == JobState.COMPLETED else None

    def get_status(self, job_id: str) -> Optional[str]:
        """Return the job's current state, or None if the id is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.state if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job and job.state == JobState.FAILED else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def job_ids(self) -> list:
        """All known job ids, in the order they were added."""
        with self._lock:
            return list(self._jobs)

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> bool:
        """Block until the job finishes. Returns True if it settled."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._work_available:
            while True:
                job = self._jobs.get(job_id)
                if job is None or job.state in (JobState.COMPLETED, JobState.FAILED):
                    return job is not None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._work_available.wait(remaining)

    def process_pending(self) -> None:
        """Process all currently queued jobs synchronously (no threads)."""
        while True:
            with self._lock:
                if not self._pending:
                    return
                job_id = self._pending.popleft()
                job = self._jobs[job_id]
                job.state = JobState.RUNNING
                job.started_at = time.time()
            self._run(job)

    def start(self) -> None:
        """Start background worker threads."""
        with self._lock:
            self._stopping = False
            for i in range(self._worker_count):
                thread = threading.Thread(
                    target=self._worker_loop, name=f"job-queue-worker-{i}", daemon=True
                )
                thread.start()
                self._threads.append(thread)

    def shutdown(self, wait: bool = True, timeout: Optional[float] = None) -> None:
        """Signal workers to stop; optionally drain first."""
        if wait:
            self.process_pending()
        with self._lock:
            self._stopping = True
            self._work_available.notify_all()
        if wait:
            for thread in self._threads:
                thread.join(timeout)
        self._threads.clear()

    # -------------------------------------------------------------- Internals

    def _default_handler(self, data: dict) -> dict:
        return {"status": "ok", "echo": dict(data), "processed_at": time.time()}

    def _unique_id(self, job_id: str) -> str:
        if job_id not in self._jobs:
            return job_id
        for suffix in itertools_count():
            candidate = f"{job_id}-{suffix}"
            if candidate not in self._jobs:
                return candidate
        return uuid.uuid4().hex

    def _run(self, job: Job) -> None:
        try:
            job.result = self._handler(job.data)
            job.state = JobState.COMPLETED
        except Exception as exc:  # noqa: BLE001 - isolate failures per job
            job.error = f"{type(exc).__name__}: {exc}"
            job.state = JobState.FAILED
        finally:
            job.finished_at = time.time()
            with self._work_available:
                self._work_available.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._work_available:
                while not self._pending and not self._stopping:
                    self._work_available.wait()
                if not self._pending:
                    return
                job_id = self._pending.popleft()
                job = self._jobs[job_id]
                job.state = JobState.RUNNING
                job.started_at = time.time()
            self._run(job)

    def __len__(self) -> int:
        return len(self._jobs)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()


def itertools_count():
    """Small helper yielding unlimited integer suffixes."""
    n = 0
    while True:
        yield n
        n += 1


if __name__ == "__main__":
    queue = JobQueue(workers=2)
    queue.start()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})

    queue.wait_for_job(job_id, timeout=5.0)
    print(job_id, queue.get_result(job_id))
    print(queue.get_status("job2"), queue.get_result("job2"))

    queue.shutdown()