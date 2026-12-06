import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


class JobStatus:
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = JobStatus.PENDING
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class JobQueue:
    """Simple in-memory FIFO job queue with background worker threads."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        num_workers: int = 1,
        poll_timeout: float = 0.05,
    ) -> None:
        self._queue: "queue.Queue[Job]" = queue.Queue()
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._handler = handler or self._default_handler
        self._poll_timeout = poll_timeout
        self._shutdown = threading.Event()
        self._workers = []

        for _ in range(max(1, int(num_workers))):
            worker = threading.Thread(target=self._worker_loop, daemon=True)
            worker.start()
            self._workers.append(worker)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
        self._queue.put(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != JobStatus.COMPLETED:
                return None
            return dict(job.result) if job.result is not None else None

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes; returns its result or None."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    return dict(job.result) if job.result is not None else None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(self._poll_timeout)

    def size(self) -> int:
        """Number of jobs not yet picked up by a worker."""
        return self._queue.qsize()

    def pending_count(self) -> int:
        with self._lock:
            return sum(
                1 for j in self._jobs.values()
                if j.status in (JobStatus.PENDING, JobStatus.PROCESSING)
            )

    def shutdown(self, wait: bool = True, block: bool = True) -> None:
        """Stop the workers. If wait=False, queued jobs are dropped."""
        self._shutdown.set()
        if not wait:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        if wait:
            for worker in self._workers:
                if block:
                    worker.join()

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": dict(data)}

    def _worker_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                job = self._queue.get(timeout=self._poll_timeout)
            except queue.Empty:
                continue
            try:
                self._run(job)
            finally:
                self._queue.task_done()

    def _run(self, job: Job) -> None:
        with self._lock:
            if self._shutdown.is_set():
                return
            job.status = JobStatus.PROCESSING
        try:
            result = self._handler(job.data)
            with self._lock:
                job.result = result if isinstance(result, dict) else {"value": result}
                job.status = JobStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
        finally:
            job.finished_at = time.time()