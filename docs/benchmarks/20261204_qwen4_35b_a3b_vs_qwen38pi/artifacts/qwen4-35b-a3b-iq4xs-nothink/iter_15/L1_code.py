from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional
import threading
import time


@dataclass
class Job:
    job_id: str
    data: dict
    status: str = "pending"  # pending, processing, completed, failed
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None


class JobQueue:
    """A basic FIFO job queue with worker thread support."""

    def __init__(self, num_workers: int = 1, processor=None):
        self._jobs: dict[str, Job] = {}
        self._queue: deque[str] = deque()
        self._lock = threading.Lock()
        self._worker_event = threading.Event()
        self._shutdown = False
        self._processor = processor or self._default_processor

        # Start worker threads
        self._workers: list[threading.Thread] = []
        for i in range(num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"job-worker-{i}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)

    # ── Public API ──────────────────────────────────────────────

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")

        with self._lock:
            self._jobs[job_id] = Job(job_id=job_id, data=data)
            self._queue.append(job_id)

        self._worker_event.set()  # wake up a worker
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict if the job completed, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "completed":
                return job.result
            return None

    def get_status(self, job_id: str) -> Optional[str]:
        """Return the current status string of a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job_info(self, job_id: str) -> Optional[dict]:
        """Return full info about a job (useful for debugging)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job.job_id,
                "status": job.status,
                "data": job.data,
                "result": job.result,
                "error": job.error,
                "created_at": job.created_at,
                "completed_at": job.completed_at,
            }

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status == "pending")

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """Block until every job is completed or failed. Returns True on success."""
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            with self._lock:
                active = any(
                    j.status in ("pending", "processing") for j in self._jobs.values()
                )
            if not active:
                return True
            if deadline and time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def shutdown(self, wait: bool = True) -> None:
        """Signal workers to stop."""
        self._shutdown = True
        self._worker_event.set()
        if wait:
            for w in self._workers:
                w.join()

    # ── Internal ────────────────────────────────────────────────

    @staticmethod
    def _default_processor(data: dict) -> dict:
        """Override or replace with real processing logic."""
        return {"status": "ok", "echo": data}

    def _next_job_id(self) -> Optional[str]:
        with self._lock:
            while self._queue:
                jid = self._queue.popleft()
                job = self._jobs.get(jid)
                if job and job.status == "pending":
                    return jid
            return None

    def _worker_loop(self) -> None:
        while not self._shutdown:
            job_id = self._next_job_id()
            if job_id is None:
                self._worker_event.clear()
                self._worker_event.wait(timeout=1.0)
                continue

            with self._lock:
                job = self._jobs[job_id]
                job.status = "processing"

            try:
                result = self._processor(job.data)
                with self._lock:
                    job.result = result
                    job.status = "completed"
                    job.completed_at = time.time()
            except Exception as exc:
                with self._lock:
                    job.error = str(exc)
                    job.status = "failed"
                    job.completed_at = time.time()

    # Context manager support
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)


# ── Quick smoke-test ────────────────────────────────────────────
if __name__ == "__main__":
    queue = JobQueue(num_workers=2)

    j1 = queue.add_job("job1", {"task": "process_data"})
    j2 = queue.add_job("job2", {"task": "another_task"})

    queue.wait_all(timeout=5)

    print(f"job1 result: {queue.get_result('job1')}")
    print(f"job2 result: {queue.get_result('job2')}")
    print(f"job1 status: {queue.get_status('job1')}")

    queue.shutdown()