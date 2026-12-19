import threading
import uuid
from collections import deque
from typing import Callable, Dict, List, Optional


class JobQueue:
    """Simple in-memory FIFO job queue with background worker threads."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        workers: int = 1,
        auto_start: bool = True,
    ) -> None:
        self._queue: deque = deque()
        self._jobs: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._workers = max(0, int(workers))
        self._threads: List[threading.Thread] = []
        self._stop = threading.Event()
        if auto_start and self._workers:
            self.start()

    # ---- public API -------------------------------------------------

    def add_job(self, job_id: Optional[str] = None, data: Optional[dict] = None) -> str:
        """Enqueue a job; returns its unique job_id."""
        job_id = job_id or uuid.uuid4().hex
        with self._cond:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = {"status": "pending", "data": data or {},
                                 "result": None, "error": None}
            self._queue.append(job_id)
            self._cond.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict if the job completed, else None."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job["status"] == "completed":
                return job["result"]
            return None

    def get_status(self, job_id: str) -> str:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else "missing"

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job completes (or fails) and return its result."""
        deadline = None if timeout is None else _now() + timeout
        with self._cond:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job["status"] in ("completed", "failed"):
                    return job["result"]
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - _now()
                    if remaining <= 0 or not self._cond.wait(remaining):
                        if job["status"] not in ("completed", "failed"):
                            return None

    def process_next(self) -> Optional[str]:
        """Process the next queued job synchronously; returns job_id or None."""
        job_id = self._take_job(block=False)
        if job_id is None:
            return None
        self._run(job_id)
        return job_id

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._jobs)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def start(self) -> None:
        for i in range(self._workers):
            t = threading.Thread(target=self._worker_loop, name=f"job-worker-{i}", daemon=True)
            self._threads.append(t)
            t.start()

    def shutdown(self, wait: bool = True, drain: bool = True) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if wait:
            for t in self._threads:
                t.join(timeout=None if drain else 5)
        self._threads.clear()

    # ---- internals --------------------------------------------------

    def _take_job(self, block: bool = True) -> Optional[str]:
        with self._cond:
            while not self._queue:
                if self._stop.is_set() or not block:
                    return None
                self._cond.wait()
            return self._queue.popleft()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            job_id = self._take_job(block=True)
            if job_id is None:
                continue
            self._run(job_id)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "running"
            data = job["data"]
        try:
            result = self._handler(data)
            with self._lock:
                job["result"] = result
                job["status"] = "completed"
        except Exception as exc:                      # noqa: BLE001
            with self._lock:
                job["status"] = "failed"
                job["error"] = repr(exc)
        finally:
            with self._cond:
                self._cond.notify_all()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", **data}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()


def _now() -> float:
    import time
    return time.monotonic()


if __name__ == "__main__":
    queue = JobQueue(workers=2)
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "sum", "values": [1, 2, 3]})
    print(queue.wait_for_result(job_id, timeout=5))
    queue.shutdown()