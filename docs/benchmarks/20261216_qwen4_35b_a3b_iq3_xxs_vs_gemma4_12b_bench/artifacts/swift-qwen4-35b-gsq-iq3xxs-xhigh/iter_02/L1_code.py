from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional

Handler = Callable[[Dict[str, Any]], Dict[str, Any]]


def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "done", "echo": data}


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    done: bool = False


class JobQueue:
    """FIFO job queue with internal result storage."""

    def __init__(self, handler: Optional[Handler] = None, background: bool = False) -> None:
        self._queue: Deque[Job] = deque()
        self._results: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._available = threading.Condition(self._lock)
        self._handler = handler or _default_handler
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        if background:
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()

    # ---------------- public API ----------------

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._results or any(j.job_id == job_id for j in self._queue):
                raise ValueError(f"duplicate job_id: {job_id}")
            self._queue.append(Job(job_id=job_id, data=dict(data)))
            self._available.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self, handler: Optional[Handler] = None) -> Optional[str]:
        """Process one job in FIFO order. Returns its job_id, or None if empty."""
        job = self._pop()
        if job is None:
            return None
        self._execute(job, handler)
        return job.job_id

    def process_all(self, handler: Optional[Handler] = None) -> List[str]:
        processed: List[str] = []
        while True:
            job = self._pop()
            if job is None:
                return processed
            self._execute(job, handler)
            processed.append(job.job_id)

    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def close(self, timeout: Optional[float] = None) -> None:
        with self._available:
            self._closed = True
            self._available.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------------- internals ----------------

    def _pop(self) -> Optional[Job]:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _execute(self, job: Job, handler: Optional[Handler] = None) -> None:
        fn = handler or self._handler
        result = fn(job.data)
        job.done = True
        with self._lock:
            self._results[job.job_id] = result

    def _worker_loop(self) -> None:
        while True:
            with self._available:
                while not self._queue and not self._closed:
                    self._available.wait()
                if self._closed and not self._queue:
                    return
                job = self._queue.popleft()
            self._execute(job)