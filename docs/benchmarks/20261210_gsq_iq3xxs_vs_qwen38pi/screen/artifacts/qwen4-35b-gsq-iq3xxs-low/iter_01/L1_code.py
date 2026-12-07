from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: JobStatus = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobQueue:
    """A minimal FIFO job queue with background workers."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        workers: int = 1,
        poll_interval: float = 0.05,
    ) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._available = threading.Condition(self._lock)

        self._handler = handler or self._default_handler
        self._workers = max(1, workers)
        self._poll_interval = poll_interval

        self._threads: list[threading.Thread] = []
        self._running = False
        self._closed = False

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the back of the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._queue.append(job)
            self._available.notify()
        return job_id

    def auto_job_id(self, data: dict) -> str:
        """Add a job with a generated unique id and return that id."""
        job_id = uuid.uuid4().hex
        with self._lock:
            self.add_job(job_id, data)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        job = self._jobs.get(job_id)
        if job is None or job.status is not JobStatus.COMPLETED:
            return None
        return job.result

    def get_status(self, job_id: str) -> JobStatus:
        try:
            return self._jobs[job_id].status
        except KeyError:
            raise KeyError(f"unknown job_id: {job_id!r}") from None

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    # ------------------------------------------------------------------ queue ops

    def next_job(self) -> Optional[Job]:
        """Pop the oldest pending job (FIFO)."""
        with self._lock:
            while True:
                if self._queue:
                    job = self._queue.popleft()
                    job.status = JobStatus.PROCESSING
                    return job
                if self._closed or self._running:
                    return None
                self._available.wait(self._poll_interval)

    def process_next(self, handler: Optional[Callable[[dict], dict]] = None) -> Optional[Job]:
        """Process one job synchronously and return it."""
        job = self.next_job()
        if job is None:
            return None
        self._run(job, handler or self._handler)
        return job

    def process_all(self, handler: Optional[Callable[[dict], dict]] = None) -> int:
        """Drain the queue synchronously; returns number of jobs processed."""
        count = 0
        while self.process_next(handler) is not None:
            count += 1
        return count

    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue) + len(self._jobs)

    # ------------------------------------------------------------------ workers

    def start(self) -> "JobQueue":
        if self._running:
            return self
        self._running = True
        self._closed = False
        for i in range(self._workers):
            t = threading.Thread(target=self._worker_loop, name=f"job-queue-{i}", daemon=True)
            self._threads.append(t)
            t.start()
        with self._available:
            self._available.notify_all()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._closed = True
        with self._available:
            self._available.notify_all()
        for t in self._threads:
            t.join(timeout)
        self._threads.clear()
        self._running = False

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ internals

    def _worker_loop(self) -> None:
        while self._running and not self._closed:
            job = self.next_job()
            if job is None:
                continue
            self._run(job, self._handler)

    def _run(self, job: Job, handler: Callable[[dict], dict]) -> None:
        try:
            result = handler(job.data)
            if not isinstance(result, dict):
                raise TypeError("handler must return a dict")
            job.result = result
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED
        finally:
            job.finished_at = time.time()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": dict(data)}


if __name__ == "__main__":
    queue = JobQueue(workers=2)
    queue.start()

    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "resize_image", "src": "a.png"})

    print(getattr(queue.get_result(job_id), "keys", None) or queue.get_result(job_id))
    while queue.get_status("job2") not in (JobStatus.COMPLETED, JobStatus.FAILED):
        time.sleep(0.01)

    print(queue.get_result(job_id))
    print(queue.get_result("job2"))
    queue.stop()