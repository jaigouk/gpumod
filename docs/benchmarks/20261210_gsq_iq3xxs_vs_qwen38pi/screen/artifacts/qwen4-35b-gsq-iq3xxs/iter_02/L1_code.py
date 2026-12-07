from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional

PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class JobQueue:
    """A minimal FIFO job queue with per-job result storage."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        autostart: bool = False,
        poll_interval: float = 0.01,
    ) -> None:
        self._pending: Deque[str] = deque()          # FIFO order of job_ids
        self._jobs: Dict[str, Job] = {}              # job_id -> Job
        self._lock = threading.Lock()
        self._handler = handler if handler is not None else self._default_handler
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._poll_interval = poll_interval
        if autostart:
            self.start()

    # ------------------------------------------------------------------
    # producer side
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return the (guaranteed unique) job_id."""
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        with self._lock:
            job_id = self._unique_id(job_id)
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._pending.append(job_id)
        return job_id

    def _unique_id(self, job_id: str) -> str:
        candidate, n = job_id, 1
        while candidate in self._jobs:
            candidate = f"{job_id}-{n}"
            n += 1
        return candidate

    # ------------------------------------------------------------------
    # consumer side (FIFO)
    # ------------------------------------------------------------------
    def process_next(self) -> Optional[Job]:
        """Pop the oldest job, run it, and return the finished Job."""
        with self._lock:
            if not self._pending:
                return None
            job = self._jobs[self._pending.popleft()]
            job.status = RUNNING
        return self._execute(job)

    def process_all(self) -> int:
        """Process every queued job; returns the number processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def _execute(self, job: Job) -> Job:
        try:
            job.result = self._handler(job.data)
            job.status = COMPLETED
        except Exception as exc:                       # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.result = None
            job.status = FAILED
        return job

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": COMPLETED, "echo": data}

    # ------------------------------------------------------------------
    # background worker
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            if self.process_next() is None:
                self._stop_event.wait(self._poll_interval)

    # ------------------------------------------------------------------
    # result access
    # ------------------------------------------------------------------
    def get_result(self, job_id: str) -> dict | None:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.status != COMPLETED:
            return None
        return job.result

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
        return job.error if job else None

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        return job is not None and job.status in (COMPLETED, FAILED)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def job_ids(self) -> list[str]:
        with self._lock:
            return list(self._jobs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __repr__(self) -> str:
        return f"<JobQueue total={len(self)} pending={self.pending_count()}>"


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    result = queue.get_result("job1")
    print(job_id, result, queue.get_result("missing"))