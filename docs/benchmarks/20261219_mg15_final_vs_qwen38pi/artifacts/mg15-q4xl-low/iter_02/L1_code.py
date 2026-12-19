from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            while self._queue:
                current_id, current_data = self._queue.popleft()
                self._results[current_id] = dict(current_data) if isinstance(current_data, dict) else current_data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return dict(result) if isinstance(result, dict) else result