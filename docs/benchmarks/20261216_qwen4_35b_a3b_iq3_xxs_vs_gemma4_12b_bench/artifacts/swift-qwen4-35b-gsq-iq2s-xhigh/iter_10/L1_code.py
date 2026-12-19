import threading
from collections import deque
from typing import Callable, Deque, Dict, Optional


class JobQueue:
    """Simple FIFO job queue processed by a background worker."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    def __init__(
        self,
        handler: Optional[Callable[[str, dict], dict]] = None,
        auto_start: bool = True,
    ) -> None:
        self._jobs: Dict[str, dict] = {}
        self._order: Deque[str] = deque()
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._closed = False
        self._worker: Optional[threading.Thread] = None
        if auto_start:
            self._worker = threading.Thread(target=self._run, name="job-queue-worker", daemon=True)
            self._worker.start()

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "ok", "data": data}

    # ------------------------------------------------------------------ public

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": self.PENDING,
                "result": None,
                "error": None,
            }
            self._order.append(job_id)
            self._available.notify()
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict once the job is DONE, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != self.DONE:
                return None
            return job["result"]

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def pending_count(self) -> int:
        with self._lock:
            return len(self._order)

    def process_next(self, timeout: Optional[float] = None) -> Optional[str]:
        """Process one job synchronously; returns its job_id or None if idle/closed."""
        job_id = self._next(timeout=timeout)
        if job_id is None:
            return None
        self._execute(job_id)
        return job_id

    def close(self, timeout: Optional[float] = None) -> None:
        """Stop accepting/processing new work and wait for the worker to exit."""
        with self._available:
            self._closed = True
            self._available.notify_all()
        if self._worker is not None:
            self._worker.join(timeout)

    # ----------------------------------------------------------------- internal

    def _next(self, timeout: Optional[float] = None) -> Optional[str]:
        with self._available:
            while not self._order:
                if self._closed:
                    return None
                self._available.wait(timeout)
                if not self._order:
                    return None
            job_id = self._order.popleft()
            self._jobs[job_id]["status"] = self.RUNNING
            return job_id

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
        try:
            result, error = self._handler(job_id, job["data"]), None
            status = self.DONE
        except Exception as exc:
            result, error, status = None, repr(exc), self.FAILED
        with self._lock:
            self._jobs[job_id].update(status=status, result=result, error=error)
            self._available.notify_all()

    def _run(self) -> None:
        while True:
            job_id = self._next()
            if job_id is None:
                return
            self._execute(job_id)