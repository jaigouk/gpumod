from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Dict, Optional


class JobQueue:
    """A simple FIFO job queue.

    Jobs are stored internally (in insertion order) until processed.
    Processing is done by `process_next()`/`process_all()`, or by an
    optional background worker thread started on instantiation.
    """

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        background: bool = True,
    ) -> None:
        self._pending: deque[str] = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}
        self._handler: Callable[[dict], dict] = handler or self._default_handler

        self._lock = threading.Lock()
        self._work_available = threading.Condition(self._lock)
        self._shutdown = False
        self._worker: Optional[threading.Thread] = None

        if background:
            self._worker = threading.Thread(
                target=self._worker_loop, name="job-queue-worker", daemon=True
            )
            self._worker.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Queue a job (FIFO) and return its job_id."""
        with self._lock:
            if job_id in self._jobs or job_id in self._results:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = dict(data)
            self._pending.append(job_id)
            self._work_available.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result if the job is completed, else None."""
        with self._lock:
            return self._results.get(job_id)

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._results

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job; return its job_id or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            data = self._jobs.pop(job_id)

        result = self._handler(data)
        with self._lock:
            self._results[job_id] = result
        return job_id

    def process_all(self) -> int:
        """Drain the queue, returning the number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def close(self) -> None:
        """Stop the background worker and process any remaining jobs."""
        with self._lock:
            self._shutdown = True
            self._work_available.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5)
        self.process_all()

    # -------------------------------------------------------------- internals

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._shutdown:
                    self._work_available.wait()
                if self._shutdown:
                    return
            self.process_next()

    # --------------------------------------------------------------- dunder

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)