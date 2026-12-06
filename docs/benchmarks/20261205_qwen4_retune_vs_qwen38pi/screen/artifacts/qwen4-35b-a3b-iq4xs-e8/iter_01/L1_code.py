from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Deque, Dict, Optional


class JobQueue:
    """A minimal FIFO job queue with an optional background worker."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        autostart: bool = True,
    ) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, Optional[dict]] = {}
        self._lock = threading.RLock()
        self._work_available = threading.Condition(self._lock)
        self._handler: Callable[[dict], dict] = handler or self._default_handler
        self._worker: Optional[threading.Thread] = None
        self._stopping = threading.Event()

        if autostart:
            self.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        with self._work_available:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = dict(data)
            self._results[job_id] = None
            self._pending.append(job_id)
            self._work_available.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not finished."""
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id!r}")
            return self._results[job_id]

    def get_job(self, job_id: str) -> Optional[dict]:
        """Return the data of a job, or None if it does not exist."""
        with self._lock:
            return self._jobs.get(job_id)

    def is_finished(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id!r}")
            return self._results[job_id] is not None

    def process_next(self) -> Optional[str]:
        """Process a single pending job synchronously. Returns its job_id."""
        with self._lock:
            job_id = self._pending.popleft() if self._pending else None
        if job_id is None:
            return None
        self._execute(job_id)
        return job_id

    def process_all(self) -> int:
        """Process every pending job synchronously. Returns count processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopping.clear()
            self._worker = threading.Thread(
                target=self._run, name="JobQueueWorker", daemon=True
            )
            self._worker.start()

    def stop(self, wait: bool = True) -> None:
        self._stopping.set()
        with self._work_available:
            self._work_available.notify_all()
        worker, self._worker = self._worker, None
        if wait and worker is not None and worker.is_alive():
            worker.join()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    # ----------------------------------------------------------- internals

    def _run(self) -> None:
        while not self._stopping.is_set():
            job_id = self._dequeue()
            if job_id is None:
                continue
            self._execute(job_id)
        self.process_all()

    def _dequeue(self) -> Optional[str]:
        with self._work_available:
            while not self._pending and not self._stopping.is_set():
                self._work_available.wait()
            return self._pending.popleft() if self._pending else None

    def _execute(self, job_id: str) -> None:
        data = self.get_job(job_id)
        if data is None:
            return
        try:
            result = {"job_id": job_id, "status": "completed", "result": self._handler(data)}
        except Exception as exc:  # noqa: BLE001
            result = {"job_id": job_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            self._results[job_id] = result

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return dict(data)