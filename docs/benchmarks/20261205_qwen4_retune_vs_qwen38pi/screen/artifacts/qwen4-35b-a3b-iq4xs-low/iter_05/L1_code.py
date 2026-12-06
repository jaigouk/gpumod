import threading
import queue
import uuid
import time
from typing import Callable, Dict, Any, Optional


class Job:
    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = "pending"  # pending | running | completed | failed
        self.result: Optional[dict] = None
        self.error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "data": self.data,
            "status": self.status,
            "result": self.result,
            "error": self.error,
        }


class JobQueue:
    """Simple FIFO job queue with worker threads."""

    def __init__(self,
                 handler: Optional[Callable[[dict], dict]] = None,
                 num_workers: int = 1,
                 maxsize: int = 0):
        self._queue: "queue.Queue[tuple[Job, threading.Event]]" = queue.Queue(maxsize=maxsize)
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._handlers: Dict[str, Callable[[dict], dict]] = {}
        self._workers: list[threading.Thread] = []
        self._running = threading.Event()
        self._default_handler = handler or (lambda data: {"status": "ok", "data": data})
        self._num_workers = num_workers

    # ---------- Public API ----------

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id}")
            job = Job(job_id, dict(data))
            self._jobs[job_id] = job
        done = threading.Event()
        self._queue.put((job, done))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "completed":
                return dict(job.result)
            return None

    def get_job_status(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job completes, then return its result (or None)."""
        done = threading.Event()
        self._queue.put((self._jobs[job_id], done)) if False else None
        # simpler: poll status
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                job = self._jobs.get(job_id)
                if job and job.status in ("completed", "failed"):
                    return dict(job.result) if job.status == "completed" else None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def register_handler(self, name: str, fn: Callable[[dict], dict]) -> None:
        self._handlers[name] = fn

    def size(self) -> int:
        return self._queue.qsize()

    # ---------- Processing ----------

    def start(self) -> None:
        """Start worker threads that process jobs in FIFO order."""
        if self._running.is_set():
            return
        self._running.set()
        for i in range(self._num_workers):
            t = threading.Thread(target=self._worker, name=f"job-worker-{i}", daemon=True)
            self._workers.append(t)
            t.start()

    def stop(self) -> None:
        self._running.clear()
        for _ in self._workers:
            self._queue.put((None, None))
        for t in self._workers:
            t.join(timeout=5)
        self._workers.clear()

    def process_all(self) -> None:
        """Process all currently queued jobs synchronously (FIFO)."""
        while True:
            try:
                job, _ = self._queue.get_nowait()
            except queue.Empty:
                break
            if job is None:
                break
            self._run_job(job)

    # ---------- Internals ----------

    def _worker(self) -> None:
        while self._running.is_set():
            job, done = self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            self._run_job(job)
            if done:
                done.set()
            self._queue.task_done()

    def _run_job(self, job: Job) -> None:
        job.status = "running"
        handler = self._handlers.get(job.data.get("task")) or self._default_handler
        try:
            job.result = handler(dict(job.data))
            job.status = "completed"
        except Exception as exc:  # noqa: BLE001
            job.error = str(exc)
            job.status = "failed"


if __name__ == "__main__":
    q = JobQueue(num_workers=2)
    q.start()
    job_id = q.add_job("job1", {"task": "process_data"})
    q.add_job("job2", {"task": "other"})
    print(q.wait(job_id, timeout=5))
    print(q.get_result(job_id))
    q.stop()