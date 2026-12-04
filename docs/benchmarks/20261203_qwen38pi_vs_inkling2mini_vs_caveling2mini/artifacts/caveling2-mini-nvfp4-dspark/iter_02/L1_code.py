from collections import deque
from threading import Lock

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}
        self._lock = Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError("duplicate job_id")
            self._jobs[job_id] = {"data": dict(data), "status": "pending"}
            self._queue.append(job_id)
            self._process_next()
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return dict(result) if result is not None else None

    def _process_next(self):
        while self._queue:
            job_id = self._queue.popleft()
            job = self._jobs[job_id]
            job["status"] = "completed"
            self._results[job_id] = {
                "job_id": job_id,
                "data": dict(job["data"]),
                "status": "completed",
            }