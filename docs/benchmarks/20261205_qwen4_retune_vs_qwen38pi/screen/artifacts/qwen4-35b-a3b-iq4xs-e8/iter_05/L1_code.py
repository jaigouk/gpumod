import queue
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional


class Job:
    """Internal representation of a single queued job."""

    __slots__ = ("job_id", "data", "handler", "result", "error", "done", "finished")

    def __init__(self, job_id: str, data: dict, handler: Optional[Callable[[dict], dict]] = None):
        self.job_id = job_id
        self.data = data if data is not None else {}
        self.handler = handler
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.done = False
        self.finished = threading.Event()

    def to_result(self) -> dict:
        if self.error is not None:
            return {"job_id": self.job_id, "status": "failed", "error": self.error}
        return {"job_id": self.job_id, "status": "completed", "result": self.result}


class JobQueue:
    """
    A simple FIFO job queue.

    Jobs are stored internally in insertion order and processed in that order.
    Results are kept in memory and retrievable by job_id via get_result().
    """

    def __init__(
        self,
        num_workers: int = 0,
        default_handler: Optional[Callable[[dict], dict]] = None,
    ):
        self._jobs: Dict[str, Job] = {}
        self._order: deque = deque()
        self._lock = threading.RLock()
        self._work: "queue.Queue[Optional[Job]]" = queue.Queue()
        self._default_handler = default_handler
        self._workers: List[threading.Thread] = []
        self._running = False

        if num_workers:
            self.start(num_workers)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        data: dict,
        handler: Optional[Callable[[dict], dict]] = None,
    ) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            job = Job(job_id, data, handler or self._default_handler)
            self._jobs[job_id] = job
            self._order.append(job_id)

        self._work.put(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict of a completed job, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or not job.done:
            return None
        return job.to_result()

    def get_status(self, job_id: str) -> str:
        """'pending' | 'running' | 'completed' | 'failed' | 'unknown'"""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return "unknown"
        if not job.finished.is_set():
            return "pending"
        return "failed" if job.error is not None else "completed"

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes, then return its result (or None)."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        job.finished.wait(timeout)
        return self.get_result(job_id)

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if not j.done)

    def process_one(self, timeout: Optional[float] = None) -> bool:
        """Process a single job synchronously. Returns False if queue empty."""
        try:
            job = self._work.get(timeout=timeout) if timeout else self._work.get_nowait()
        except queue.Empty:
            return False
        if job is None:
            return True
        self._execute(job)
        return True

    def process_all(self, timeout: float = 0.05) -> None:
        """Process every queued job synchronously (drain the queue)."""
        while self.process_one(timeout=timeout):
            pass

    def clear(self) -> None:
        """Drop all pending (unprocessed) jobs and their results."""
        with self._lock:
            keep = [j for j in self._jobs.values() if not j.done]
            self._jobs = {j.job_id: j for j in keep}
            self._order = deque(j.job_id for j in keep)
        while True:
            try:
                item = self._work.get_nowait()
            except queue.Empty:
                break
            if item is None or item.done:
                continue

    # ------------------------------------------------------------------ #
    # Worker management (optional background processing)
    # ------------------------------------------------------------------ #
    def start(self, num_workers: int = 1) -> None:
        if self._running:
            return
        self._running = True
        for _ in range(num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()
            self._workers.append(t)

    def stop(self, wait: bool = True) -> None:
        self._running = False
        for _ in self._workers:
            self._work.put(None)  # sentinel to unblock workers
        if wait:
            for t in self._workers:
                t.join()
        self._workers.clear()

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _worker_loop(self) -> None:
        while self._running:
            job = self._work.get()
            if job is None:
                self._work.task_done()
                continue
            try:
                self._execute(job)
            finally:
                self._work.task_done()

    def _execute(self, job: Job) -> None:
        try:
            handler = job.handler or self._default_handler
            job.result = handler(job.data) if handler else dict(job.data)
            if not isinstance(job.result, dict):
                job.result = {"value": job.result}
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            job.done = True
            job.finished.set()


if __name__ == "__main__":
    def handler(data: dict) -> dict:
        return {"processed": data.get("task"), "sum": sum(data.get("numbers", []))}

    q = JobQueue(default_handler=handler)
    q.add_job("job1", {"task": "process_data", "numbers": [1, 2, 3]})
    q.add_job("job2", {"task": "sum", "numbers": [4, 5]})
    q.process_all()
    print(q.get_result("job1"))
    print(q.get_result("job2"))
    print(q.get_result("missing"))