"""A basic in-memory job queue with FIFO ordering."""

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


@dataclass
class Job:
    job_id: str
    data: dict
    result: Optional[dict] = None
    error: Optional[str] = None
    status: str = "queued"  # queued | running | done | failed


class JobQueue:
    """Simple job queue.

    Jobs are stored in insertion order and processed FIFO by `process_next()`
    or the automatic background worker started with `start()`.
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._queue: deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._lock = __import__("threading").RLock()
        self._handler = handler or self._default_handler
        self._stopped = __import__("threading").Event()
        self._worker = None

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        job = Job(job_id=job_id, data=dict(data))
        with self._lock:
            self._jobs[job_id] = job
            self._queue.append(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.status != "done":
            return None
        return job.result

    # -------------------------------------------------------- Processing

    def process_next(self) -> Optional[Job]:
        """Process and return the next job, or None if the queue is empty."""
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
            job.status = "running"

        try:
            result = self._handler(dict(job.data))
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
            return job

        with self._lock:
            job.status = "done"
            job.result = result if isinstance(result, dict) else {"value": result}
        return job

    def process_all(self) -> int:
        """Process every queued job. Returns the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def start(self) -> "JobQueue":
        """Start a background worker thread."""
        if self._worker is None or not self._worker.is_alive():
            self._stopped.clear()
            self._worker = __import__("threading").Thread(
                target=self._run, daemon=True, name="JobQueueWorker"
            )
            self._worker.start()
        return self

    def stop(self) -> None:
        """Signal the background worker to stop and wait for it."""
        self._stopped.set()
        if self._worker is not None:
            self._worker.join(timeout=5)

    # ------------------------------------------------------- Introspection

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    # ------------------------------------------------------------- Internals

    def _run(self) -> None:
        import time

        while not self._stopped.is_set():
            if self.process_next() is None:
                time.sleep(0.01)

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"echo": data, "ok": True}

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    result = queue.get_result(job_id)
    print(job_id, result)