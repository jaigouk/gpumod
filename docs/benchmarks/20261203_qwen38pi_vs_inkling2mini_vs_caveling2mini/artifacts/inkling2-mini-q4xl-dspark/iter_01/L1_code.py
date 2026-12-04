from collections import deque
from typing import Dict, Any
import threading


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._pending: deque = deque()
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._jobs[job_id] = {
                "data": dict(data),
                "status": "pending",
                "result": None,
                "error": None,
            }
            self._pending.append(job_id)
            return job_id

    def process_next(self) -> str | None:
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            job = self._jobs[job_id]

            try:
                result = {
                    "job_id": job_id,
                    "status": "completed",
                    "data": job["data"],
                }
                job["result"] = result
                job["status"] = "completed"
            except Exception as exc:
                job["status"] = "failed"
                job["error"] = str(exc)

            return job_id

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return dict(job["result"])