from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Callable, Dict, Optional


class JobQueue:
    """A minimal FIFO job queue with a background worker."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        autostart: bool = True,
    ) -> None:
        self._handler = handler or self._default_handler
        self._cond = threading.Condition()
        self._pending: deque = deque()          # FIFO order
        self._results: Dict[str, dict] = {}     # job_id -> result dict
        self._stopped = False
        self._worker: Optional[threading.Thread] = None
        if autostart:
            self._worker = threading.Thread(
                target=self._run, name="job-queue-worker", daemon=True
            )
            self._worker.start()

    # -- public API ---------------------------------------------------------

    def add_job(self, job_id: str, data: dict) -> str:
        """Append a job to the back of the queue and return its job_id."""
        if not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._cond:
            if job_id in self._results or any(job["id"] == job_id for job in self._pending):
                raise KeyError(f"duplicate job_id: {job_id}")
            self._pending.append({"id": job_id, "data": dict(data or {})})
            self._cond.notify_all()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, else None."""
        with self._cond:
            result = self._results.get(job_id)
            return result if result is not None and result.get("status") == "completed" else None

    def wait_for_result(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until job_id has a result (or timeout expires)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while job_id not in self._results:
                if self._stopped:
                    return None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                else:
                    self._cond.wait()
            result = self._results[job_id]
            return result if result.get("status") == "completed" else None

    def process_next(self) -> str | None:
        """Manually run the oldest pending job; returns its job_id or None."""
        with self._cond:
            if not self._pending:
                return None
            job = self._pending.popleft()
        self._execute(job)
        return job["id"]

    def process_all(self) -> int:
        """Process every currently pending job; returns how many ran."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    @property
    def pending_count(self) -> int:
        with self._cond:
            return len(self._pending)

    def shutdown(self, wait: bool = True) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if wait and self._worker is not None:
            self._worker.join()

    # -- internals ----------------------------------------------------------

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                job = self._pending.popleft()
            self._execute(job)

    def _execute(self, job: dict) -> None:
        try:
            payload = self._handler(job["data"])
            result = {"job_id": job["id"], "status": "completed", "result": payload}
        except Exception as exc:  # noqa: BLE001
            result = {"job_id": job["id"], "status": "failed", "error": str(exc)}
        with self._cond:
            self._results[job["id"]] = result
            self._cond.notify_all()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "ok", "data": data}


if __name__ == "__main__":
    queue = JobQueue(autostart=False)
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "process_data"})
    print(queue.get_result("job1"))  # None: not processed yet
    queue.process_all()
    print(queue.get_result("job1"))