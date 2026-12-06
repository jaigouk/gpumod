import threading
import queue as _queue
from collections import deque
from typing import Any, Callable, Dict, Optional, Tuple


class JobQueue:
    """A simple FIFO job queue with background processing."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        auto_start: bool = True,
    ) -> None:
        self._jobs: deque = deque()                 # pending jobs (FIFO)
        self._results: Dict[str, dict] = {}        # completed job results
        self._lock = threading.Lock()
        self._handler = handler or self._default_handler
        self._work: _queue.Queue = _queue.Queue()  # internal dispatch queue
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        if auto_start:
            self.start()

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
            if any(j[0] == job_id for j in self._jobs) or job_id in self._results:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs.append((job_id, data))

        self._work.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict for a completed job, else None."""
        with self._lock:
            return self._results.get(job_id)

    def is_complete(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._results

    def is_pending(self, job_id: str) -> bool:
        with self._lock:
            return any(j[0] == job_id for j in self._jobs)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes; returns its result or None on timeout."""
        deadline = None if timeout is None else _now() + timeout
        while True:
            result = self.get_result(job_id)
            if result is not None:
                return result
            if deadline is not None and _now() >= deadline:
                return None
            _sleep(0.01)

    def drain(self, timeout: Optional[float] = None) -> None:
        """Process all currently queued jobs (synchronously)."""
        while True:
            with self._lock:
                if not self._jobs:
                    return
            try:
                self._work.get(timeout=timeout or 1.0)
            except _queue.Empty:
                return

    # ------------------------------------------------------------------ #
    # Worker control
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def stop(self, wait: bool = True) -> None:
        self._stop_event.set()
        self._work.put(None)  # sentinel to wake the worker
        if wait and self._worker is not None:
            self._worker.join(timeout=5.0)
            self._worker = None

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        while not self._stop_event.is_set():
            item = self._work.get()
            if item is None:
                continue
            job_id, data = item
            try:
                result = self._handler(data)
            except Exception as exc:  # noqa: BLE001
                result = {"status": "failed", "error": str(exc)}
            with self._lock:
                if any(j[0] == job_id for j in self._jobs):
                    self._jobs.remove((job_id, data))
                self._results[job_id] = result
            self._work.task_done()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs) + len(self._results)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


try:
    from time import monotonic as _now, sleep as _sleep
except ImportError:  # pragma: no cover
    from time import time as _now, sleep as _sleep