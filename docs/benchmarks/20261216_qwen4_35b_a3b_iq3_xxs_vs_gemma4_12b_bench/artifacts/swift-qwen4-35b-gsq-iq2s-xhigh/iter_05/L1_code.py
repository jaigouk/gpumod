import threading
import time
import traceback
from collections import deque
from typing import Callable, Dict, Optional


class Job:
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    __slots__ = ("job_id", "data", "status", "result", "error")

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = self.PENDING
        self.result: Optional[dict] = None
        self.error: Optional[str] = None


class JobQueue:
    """Simple FIFO job queue with an optional background worker thread."""

    def __init__(self, handler: Optional[Callable[[str, dict], dict]] = None,
                 autostart: bool = False):
        self._jobs: Dict[str, Job] = {}
        self._order: deque = deque()          # FIFO of job_ids
        self._lock = threading.Lock()
        self._work = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id, dict(data))
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._work.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.result if job and job.status == Job.DONE else None

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._order)

    # --------------------------------------------------------- processing

    def process_next(self) -> Optional[str]:
        """Process one job (FIFO). Returns the job_id processed, or None."""
        with self._lock:
            if not self._order:
                return None
            job = self._jobs[self._order.popleft()]
            job.status = Job.RUNNING

        try:
            result = self._handler(job.job_id, job.data)
        except Exception as exc:
            with self._lock:
                job.status = Job.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
            return job.job_id

        with self._lock:
            job.status = Job.DONE
            job.result = result if isinstance(result, dict) else {"result": result}
        return job.job_id

    def process_all(self) -> int:
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def _default_handler(self, job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "done", "data": dict(data)}

    # ------------------------------------------------------- worker thread

    def start(self) -> None:
        with self._lock:
            if self._worker is not None:
                return
            self._stop.clear()
            self._worker = threading.Thread(target=self._run, name="job-queue", daemon=True)
            self._worker.start()

    def stop(self, timeout: float = 2.0) -> None:
        with self._lock:
            worker = self._worker
            self._stop.set()
            self._work.notify_all()
        if worker:
            worker.join(timeout)
        with self._lock:
            self._worker = None

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._work:
                while not self._order and not self._stop.is_set():
                    self._work.wait(0.1)
                if not self._order:
                    continue
            self.process_next()

    # ---------------------------------------------------- context manager

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)