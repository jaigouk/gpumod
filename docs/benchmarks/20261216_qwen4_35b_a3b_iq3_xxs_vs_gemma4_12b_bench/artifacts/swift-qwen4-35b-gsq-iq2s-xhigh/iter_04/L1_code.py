"""Basic FIFO job queue with a background worker thread."""

import threading
import uuid
import time
from collections import deque
from typing import Any, Callable, Dict, Optional


class JobQueue:
    """FIFO job queue.

    Statuses: pending -> running -> completed | failed
    """

    def __init__(
        self,
        handler: Optional[Callable[[dict], Any]] = None,
        poll_interval: float = 0.05,
    ) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._pending: deque = deque()
        self._handler = handler or (lambda data: {"status": "done", "data": data})
        self._poll = poll_interval
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None

    # ---------------- public API ----------------

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": dict(data),
                "status": "pending",
                "result": None,
                "error": None,
            }
            self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return dict(job["result"])

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            result = self.get_result(job_id)
            status = self.status(job_id)
            if result is not None or status in ("failed", None):
                return result
            if end is not None and time.monotonic() >= end:
                return None
            time.sleep(self._poll)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    # ---------------- worker ----------------

    def start(self) -> "JobQueue":
        if self._worker is not None and self._worker.is_alive():
            return self
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._worker:
            self._worker.join(timeout)
            self._worker = None

    def process_next(self) -> Optional[str]:
        """Process one queued job synchronously (useful for tests)."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job["status"] = "running"
        return self._execute(job_id)

    def drain(self) -> None:
        while self.process_next() is not None:
            pass

    def __enter__(self) -> "JobQueue":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ---------------- internals ----------------

    def _run(self) -> None:
        while not self._stop.is_set():
            job_id = self._process_next_locked()
            if job_id is None:
                self._stop.wait(self._poll)

    def _process_next_locked(self) -> Optional[str]:
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            self._jobs[job_id]["status"] = "running"
        return self._execute(job_id)

    def _execute(self, job_id: str) -> str:
        job = self._jobs[job_id]
        try:
            outcome = self._handler(job["data"])
            result = outcome if isinstance(outcome, dict) else {"result": outcome}
            with self._lock:
                job["result"] = dict(result)
                job["status"] = "completed"
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job["error"] = repr(exc)
                job["status"] = "failed"
        return job_id


if __name__ == "__main__":
    with JobQueue(handler=lambda d: {"echo": d}) as q:
        jid = q.add_job("job1", {"task": "process_data"})
        print(jid, q.wait(jid, timeout=5))