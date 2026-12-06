import queue
import threading
import uuid
from typing import Any, Callable, Dict, Optional


class JobQueue:
    """Basic FIFO job queue with background processing."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None):
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._jobs: Dict[str, dict] = {}          # job_id -> job record
        self._lock = threading.Lock()
        self._handler = handler or self._default_handler
        self._running = True
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "pending",
                "result": None,
                "error": None,
            }
        self._queue.put(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return job["result"]

    def _process_loop(self) -> None:
        while self._running:
            try:
                job_id = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "processing"
                result = self._handler(job["data"])
                with self._lock:
                    job["status"] = "completed"
                    job["result"] = result
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = str(exc)
            finally:
                self._queue.task_done()

    def shutdown(self) -> None:
        self._running = False
        self._worker.join(timeout=1)