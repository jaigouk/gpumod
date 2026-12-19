"""Basic FIFO job queue."""

from collections import deque
from typing import Callable, Optional
import threading


class JobQueue:
    """A simple first-in-first-out job queue.

    Jobs are enqueued as (job_id, data) pairs and processed in order.
    Results are retrievable by job_id once a job is done.
    """

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None, auto_start: bool = True):
        self._pending: deque[str] = deque()      # FIFO order of job_ids
        self._payload: dict[str, dict] = {}      # job_id -> input data
        self._results: dict[str, dict] = {}      # job_id -> result data
        self._status: dict[str, str] = {}        # job_id -> pending|processing|done|failed
        self._handler = handler or (lambda data: {"status": "ok", "echo": data})
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._stop = threading.Event()
        if auto_start:
            self.start()

    # ---------- public API ----------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._payload:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._payload[job_id] = data
            self._status[job_id] = "pending"
            self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            return self._status.get(job_id)

    def size(self) -> int:
        with self._lock:
            return len(self._pending)

    # ---------- processing ----------

    def process_next(self) -> Optional[str]:
        """Pop the oldest job and process it synchronously. Returns job_id or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            self._status[job_id] = "processing"
            data = self._payload[job_id]

        try:
            result = self._handler(data)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._status[job_id] = "failed"
                self._results[job_id] = {"status": "error", "error": str(exc)}
            return job_id

        with self._lock:
            self._status[job_id] = "done"
            self._results[job_id] = result
        return job_id

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass

    def start(self) -> None:
        if self._worker is None:
            self._stop.clear()
            self._worker = threading.Thread(target=self._run, daemon=True)
            self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=1)
            self._worker = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # ---------- internals ----------

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.process_next() is None:
                self._stop.wait(0.05)


if __name__ == "__main__":
    with JobQueue(handler=lambda d: {"status": "ok", "task": d.get("task")}) as queue:
        queue.add_job("job1", {"task": "process_data"})
        queue.add_job("job2", {"task": "summarize"})
        queue.process_all()
        print(queue.get_result("job1"))
        print(queue.get_result("job2"))