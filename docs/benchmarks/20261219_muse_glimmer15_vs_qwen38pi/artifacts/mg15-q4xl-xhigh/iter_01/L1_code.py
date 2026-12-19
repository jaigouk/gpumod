from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self.queue = self._queue = deque()
        self.jobs = self._jobs = {}
        self.results = self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            stored_data = dict(data) if isinstance(data, dict) else data
            self._queue.append((job_id, stored_data))
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": stored_data,
                "status": "pending",
            }
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
        return dict(result) if result is not None else None

    def process_next(self) -> dict | None:
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            result = {
                "job_id": job_id,
                "status": "completed",
                "data": data,
            }
            self._results[job_id] = result
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["result"] = result
        return result

    def process_all(self) -> list[dict]:
        processed = []
        while True:
            result = self.process_next()
            if result is None:
                break
            processed.append(result)
        return processed

    def process_jobs(self) -> list[dict]:
        return self.process_all()

    def process(self) -> list[dict]:
        return self.process_all()

    def __len__(self) -> int:
        return len(self._queue)