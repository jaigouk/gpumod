from collections import deque
from threading import Lock, Thread
from typing import Dict, Optional


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}
        self._lock = Lock()
        self._worker = Thread(target=self._run, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "pending",
            }
            self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    # Wait briefly to avoid busy-waiting
                    pass
                else:
                    job_id = self._queue.popleft()
                    job = self._jobs.get(job_id)
                    if job is None:
                        continue
                    job["status"] = "processing"
            if job is not None:
                result = {
                    "job_id": job_id,
                    "data": job["data"],
                    "status": "completed",
                }
                with self._lock:
                    job["status"] = "completed"
                    self._results[job_id] = result
            import time

            time.sleep(0.01)

    def process_next(self) -> Optional[dict]:
        with self._lock:
            if not self._queue:
                return None
            job_id = self._queue.popleft()
            job = self._jobs.get(job_id)
        if job is None:
            return None
        result = {
            "job_id": job_id,
            "data": job["data"],
            "status": "completed",
        }
        with self._lock:
            job["status"] = "completed"
            self._results[job_id] = result
        return result

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass