import threading
import queue
import time
from collections import deque
from typing import Any, Callable, Dict, Optional


class Job:
    __slots__ = ("job_id", "data", "status", "result", "error", "created_at")

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.status = Job.PENDING
        self.result = None
        self.error = None
        self.created_at = time.time()


class JobQueue:
    """A simple FIFO job queue processed by background worker threads."""

    def __init__(self, num_workers: int = 1, handler: Optional[Callable[[dict], dict]] = None,
                 poll_timeout: float = 0.1):
        self._jobs: Dict[str, Job] = {}
        self._order: deque = deque()          # FIFO ordering of job_ids
        self._lock = threading.Lock()
        self._work_queue: "queue.Queue[Job]" = queue.Queue()
        self._poll_timeout = poll_timeout
        self._handler = handler or self._default_handler
        self._workers: list = []
        self._running = False
        self._start_workers(num_workers)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id, data)
            self._jobs[job_id] = job
            self._order.append(job_id)

        self._work_queue.put(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job (None if not finished/unknown)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == Job.COMPLETED:
                return job.result
            return None

    def get_status(self, job_id: str) -> Optional[str]:
        """Return the current status of a job, or None if unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def get_job(self, job_id: str) -> Optional[dict]:
        """Return a snapshot dict describing a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job.job_id,
                "data": job.data,
                "status": job.status,
                "result": job.result,
                "error": job.error,
                "created_at": job.created_at,
            }

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values()
                       if j.status in (Job.PENDING, Job.RUNNING))

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """Block until all queued jobs are finished. Returns True on success."""
        deadline = None if timeout is None else time.time() + timeout
        while True:
            with self._lock:
                done = all(j.status in (Job.COMPLETED, Job.FAILED)
                           for j in self._jobs.values())
            if done:
                return True
            if deadline is not None and time.time() >= deadline:
                return False
            time.sleep(self._poll_timeout)

    def clear(self) -> None:
        """Drop all pending/running job references (does not stop workers)."""
        with self._lock:
            self._jobs.clear()
            self._order.clear()
        while not self._work_queue.empty():
            try:
                self._work_queue.get_nowait()
            except queue.Empty:
                break

    # ------------------------------------------------------------------ #
    # Worker management
    # ------------------------------------------------------------------ #
    def _start_workers(self, num_workers: int) -> None:
        if self._running:
            return
        self._running = True
        for i in range(max(1, num_workers)):
            t = threading.Thread(target=self._worker_loop,
                                 name=f"job-queue-worker-{i}",
                                 daemon=True)
            self._workers.append(t)
            t.start()

    def stop(self, wait: bool = True) -> None:
        """Signal workers to shut down."""
        self._running = False
        for _ in range(len(self._workers)):
            self._work_queue.put(None)  # sentinel
        if wait:
            for t in self._workers:
                t.join(timeout=5)
        self._workers.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    def _worker_loop(self) -> None:
        while self._running:
            try:
                job = self._work_queue.get(timeout=self._poll_timeout)
            except queue.Empty:
                continue
            if job is None:  # shutdown sentinel
                break
            self._process(job)
            self._work_queue.task_done()

    def _process(self, job: Job) -> None:
        with self._lock:
            if job.status != Job.PENDING:
                return
            job.status = Job.RUNNING
        try:
            result = self._handler(job.data)
            with self._lock:
                job.result = result if isinstance(result, dict) else {"value": result}
                job.status = Job.COMPLETED
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = Job.FAILED

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "echo": data}


if __name__ == "__main__":
    with JobQueue(num_workers=2) as queue_:
        jid = queue_.add_job("job1", {"task": "process_data"})
        queue_.add_job("job2", {"task": "another"})
        queue_.wait_all(timeout=5)
        print(jid, queue_.get_result(jid))
        print(queue_.get_result("job2"))