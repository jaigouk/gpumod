import time
import uuid
from collections import deque
from typing import Any, Callable, Dict, Optional


class Job:
    """Represents a single job in the queue."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = Job.PENDING
        self.result: Optional[dict] = None
        self.created_at = time.time()

    def __repr__(self) -> str:
        return f"Job(job_id={self.job_id!r}, status={self.status!r})"


class JobQueue:
    """
    A simple FIFO job queue.

    Jobs are stored internally and processed in the order they were added.
    A background worker thread processes jobs automatically.
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None,
                 auto_start: bool = True):
        self._jobs: Dict[str, Job] = {}
        self._queue: deque[str] = deque()
        self._handler = handler or self._default_handler
        self._running = False
        self._shutdown = False

        if auto_start:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id!r}")

        job = Job(job_id, data)
        self._jobs[job_id] = job
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """
        Return the result of a completed job.

        Returns None if the job does not exist or has not completed yet.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.status == Job.COMPLETED:
            return job.result
        return None

    def get_status(self, job_id: str) -> Optional[str]:
        """Return the status of a job, or None if it does not exist."""
        job = self._jobs.get(job_id)
        return job.status if job else None

    def pending_count(self) -> int:
        """Number of jobs waiting in the queue."""
        return len(self._queue)

    # ------------------------------------------------------------------ #
    # Worker management
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start the background worker thread."""
        if self._running:
            return
        self._shutdown = False
        self._running = True
        self._worker = __import__("threading").Thread(
            target=self._run, name="JobQueueWorker", daemon=True
        )
        self._worker.start()

    def stop(self, wait: bool = True) -> None:
        """Signal the worker to stop and optionally wait for it."""
        self._shutdown = True
        if wait and hasattr(self, "_worker"):
            self._worker.join(timeout=5)
        self._running = False

    def process_all(self) -> None:
        """Process every queued job synchronously (useful for tests)."""
        while self._queue:
            self._process_next()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    @staticmethod
    def _default_handler(data: dict) -> dict:
        """Default handler: echo the data back as the result."""
        return {"status": "ok", "data": data}

    def _run(self) -> None:
        import threading

        while not self._shutdown:
            try:
                self._process_next(block=True)
            except Exception:
                # Keep the worker alive even if a job raises unexpectedly.
                continue

    def _process_next(self, block: bool = False) -> None:
        import threading

        job_id = None
        if block:
            deadline = time.time() + 0.1
            while not self._queue and not self._shutdown:
                if time.time() > deadline:
                    return
                time.sleep(0.01)
            if not self._queue:
                return
            job_id = self._queue.popleft()
        else:
            if not self._queue:
                return
            job_id = self._queue.popleft()

        job = self._jobs.get(job_id)
        if job is None:
            return

        job.status = Job.PROCESSING
        try:
            job.result = self._handler(job.data)
            job.status = Job.COMPLETED
        except Exception as exc:
            job.result = {"error": str(exc)}
            job.status = Job.FAILED

    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs


if __name__ == "__main__":
    queue = JobQueue(auto_start=False)
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_all()
    print(job_id, queue.get_result("job1"))