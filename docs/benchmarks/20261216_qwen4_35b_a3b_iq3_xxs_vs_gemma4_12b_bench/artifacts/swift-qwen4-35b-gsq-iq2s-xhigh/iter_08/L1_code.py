import threading
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional


class JobQueue:
    """Simple FIFO job queue with a background worker thread."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._handler = handler or (lambda data: {"status": "ok", "data": data})
        self._queue: Deque[str] = deque()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cond = threading.Condition()
        self._shutdown = False
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._cond:
            if job_id in self._jobs:
                raise ValueError(f"job_id already exists: {job_id}")
            self._jobs[job_id] = {"data": data, "status": "pending", "result": None}
            self._queue.append(job_id)
            self._cond.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "completed":
                return None
            return job["result"]

    def status(self, job_id: str) -> Optional[str]:
        with self._cond:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def _process_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._shutdown:
                    self._cond.wait()
                if self._shutdown and not self._queue:
                    return
                if not self._queue:
                    continue
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
            try:
                result = self._handler(job["data"])
                status = "completed"
            except Exception as exc:  # noqa: BLE001
                result = {"error": str(exc)}
                status = "failed"
            with self._cond:
                job["status"] = status
                job["result"] = result
                self._cond.notify_all()

    def shutdown(self) -> None:
        with self._cond:
            self._shutdown = True
            self._cond.notify_all()
        self._worker.join()