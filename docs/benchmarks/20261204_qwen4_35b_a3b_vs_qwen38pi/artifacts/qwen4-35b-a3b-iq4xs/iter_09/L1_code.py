from __future__ import annotations

import threading
import uuid
from collections import OrderedDict, deque
from typing import Callable, Deque, Dict, Optional


class JobQueue:
    """A minimal FIFO job queue with background processing."""

    def __init__(self, handler: Optional[Callable[[str, dict], dict]] = None):
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._pending: Deque[tuple[str, dict]] = deque()
        self._results: Dict[str, dict] = {}
        self._status: Dict[str, str] = {}
        self._handler = handler or self._default_handler
        self._shutdown = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Enqueue a job and return its job_id."""
        if job_id is None:
            job_id = str(uuid.uuid4())

        with self._lock:
            if job_id in self._status:
                raise ValueError(f"Duplicate job_id: {job_id}")
            self._status[job_id] = "pending"
            self._pending.append((job_id, dict(data)))
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not finished."""
        with self._lock:
            return self._results.get(job_id)

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            return self._status.get(job_id)

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes; returns its result or None on timeout."""
        with self._not_empty:
            self._not_empty.wait_for(
                lambda: job_id not in self._status or self._status[job_id] != "pending",
                timeout=timeout,
            )
            return self._results.get(job_id)

    def shutdown(self, wait: bool = True) -> None:
        self._shutdown.set()
        with self._lock:
            self._not_empty.notify_all()
        if wait:
            self._worker.join()

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    # --------------------------------------------------------- internals

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "completed", "result": data}

    def _run(self) -> None:
        while not self._shutdown.is_set():
            with self._lock:
                while not self._pending and not self._shutdown.is_set():
                    self._not_empty.wait()
                if self._pending:
                    job_id, data = self._pending.popleft()  # FIFO
                    self._status[job_id] = "running"
                else:
                    continue

            try:
                result = self._handler(job_id, data)
                if not isinstance(result, dict):
                    result = {"job_id": job_id, "status": "completed", "result": result}
            except Exception as exc:  # noqa: BLE001
                result = {"job_id": job_id, "status": "failed", "error": str(exc)}

            with self._lock:
                self._results[job_id] = result
                self._status[job_id] = result.get("status", "completed")
                self._not_empty.notify_all()