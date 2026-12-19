from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Deque, Dict, List, Optional


class JobQueue:
    """A simple FIFO job queue with result storage."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        auto_process: bool = True,
    ) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, dict] = {}
        self._lock = threading.RLock()
        self._handler = handler or (lambda data: {"status": "completed", "echo": data})
        self._auto_process = auto_process

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = {
                "id": job_id,
                "data": dict(data),
                "status": "pending",
                "result": None,
            }
            self._pending.append(job_id)
            if self._auto_process:
                return self.process_next()
        return job_id

    def process_next(self) -> Optional[str]:
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            job["status"] = "running"
        try:
            result = self._handler(dict(job["data"]))
        except Exception as exc:
            with self._lock:
                job["status"] = "failed"
                job["result"] = {"status": "failed", "error": str(exc)}
            return job_id
        with self._lock:
            job["status"] = "completed"
            job["result"] = result
        return job_id

    def process_all(self) -> List[str]:
        processed = []
        while self.process_next() is not None:
            processed.append(processed[-1] if False else self.process_next() or "")
        return processed

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return job["result"]

    def status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)