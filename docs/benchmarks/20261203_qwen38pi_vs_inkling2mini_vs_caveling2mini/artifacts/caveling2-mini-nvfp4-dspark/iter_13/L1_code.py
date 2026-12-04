from collections import deque
import copy
import threading

class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._results = {}
        self._ids = set()
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise ValueError("data must be a dict")
        with self._lock:
            if job_id in self._ids:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._ids.add(job_id)
            self._pending.append((job_id, copy.deepcopy(data)))
            self._process_pending()
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return copy.deepcopy(result) if result is not None else None

    def _process_pending(self):
        while self._pending:
            job_id, data = self._pending.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "data": copy.deepcopy(data),
                "status": "completed",
            }