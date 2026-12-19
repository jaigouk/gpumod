from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Deque, Optional


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None
    completed: bool = False


class JobQueue:
    """Simple FIFO job queue that stores jobs until they are processed."""

    def __init__(
        self,
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self._pending: Deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}
        self._handler = handler or self._default_handler
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._pending.append(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or not job.completed:
            return None
        return job.result

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None."""
        with self._lock:
            if not self._pending:
                return None
            job = self._pending.popleft()
            handler = self._handler
        try:
            result = handler(job.data)
            if not isinstance(result, dict):
                result = {"value": result}
            job.result = result
        except Exception as exc:  # noqa: BLE001
            job.result = {"error": str(exc)}
        job.completed = True
        return job.job_id

    def process_all(self) -> int:
        """Drain the queue in FIFO order. Returns number of jobs processed."""
        count = 0
        while self.process_next() is not None:
            count += 1
        return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)

    # --------------------------------------------------------------- worker

    def start_worker(self) -> None:
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def stop_worker(self) -> None:
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.join()

    def _run_worker(self) -> None:
        while True:
            if self.process_next() is None:
                break

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _default_handler(data: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "done", "echo": data}