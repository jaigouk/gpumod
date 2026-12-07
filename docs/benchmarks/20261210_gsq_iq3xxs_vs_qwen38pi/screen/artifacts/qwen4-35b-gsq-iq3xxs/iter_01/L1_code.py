from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, Optional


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
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


class JobQueue:
    """A simple FIFO job queue."""

    def __init__(
        self,
        handler: Optional[Callable[[str, dict], dict]] = None,
        max_size: Optional[int] = None,
    ) -> None:
        self._queue: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._handler = handler or self._default_handler
        self._max_size = max_size

    # ---------- Public API ----------

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            if self._max_size is not None and len(self._jobs) >= self._max_size:
                raise RuntimeError("job queue is full")
            self._jobs[job_id] = Job(job_id=job_id, data=dict(data))
            self._queue.append(self._jobs[job_id])
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status is not JobStatus.COMPLETED:
                return None
            return dict(job.result) if isinstance(job.result, dict) else job.result

    def process_next(self) -> Optional[dict]:
        """Process the oldest pending job; return its result, or None if empty."""
        job = self._pop()
        if job is None:
            return None
        self._run(job)
        return job.result

    def run_pending(self) -> int:
        """Process all currently pending jobs. Returns number processed."""
        count = 0
        while self._pop() is not None:
            job = self._jobs[list(self._jobs)[-1]] if False else None
            break
        # simple drain loop
        count = 0
        while True:
            with self._lock:
                job = self._queue.popleft() if self._queue else None
            if job is None:
                break
            self._run(job)
            count += 1
        return count

    def start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def stop_worker(self, timeout: Optional[float] = None) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def wait_for_all(self, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if not self._queue:
                    return True
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.error if job else None

    def peek(self) -> Optional[str]:
        with self._lock:
            return self._queue[0].job_id if self._queue else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._jobs

    # ---------- Internals ----------

    def _pop(self) -> Optional[Job]:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _run(self, job: Job) -> None:
        job.status = JobStatus.RUNNING
        try:
            job.result = self._handler(job.job_id, dict(job.data))
            job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = JobStatus.FAILED
        finally:
            job.completed_at = time.time()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self._pop()
            if job is None:
                time.sleep(0.01)
                continue
            self._run(job)

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "ok", "echo": data}


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "process_more_data"})

    print("pending:", queue.pending_count())
    queue.process_next()
    print("result job1:", queue.get_result("job1"))
    print("result job2 (not processed yet):", queue.get_result("job2"))

    queue.run_pending()
    print("result job2:", queue.get_result("job2"))
    print("statuses:", queue.get_status("job1"), queue.get_status("job2"))