from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._pending = deque()
        self._pending_data = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            candidate = job_id
            suffix = 2
            while candidate in self._pending_data or candidate in self._results:
                candidate = f"{job_id}_{suffix}"
                suffix += 1
            self._pending.append(candidate)
            self._pending_data[candidate] = data
            return candidate

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> str | None:
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
            data = self._pending_data.pop(job_id)
            self._results[job_id] = {
                "job_id": job_id,
                "status": "completed",
                "data": data,
            }
            return job_id

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)