from collections import deque
import uuid

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        unique_id = job_id
        if unique_id in self._jobs or unique_id in self._results:
            unique_id = f"{job_id}_{uuid.uuid4().hex[:8]}"
        job = {"job_id": unique_id, "data": data}
        self._queue.append(job)
        self._jobs[unique_id] = job
        self._process_next()
        return unique_id

    def _process_next(self):
        if not self._queue:
            return None
        job = self._queue.popleft()
        self._results[job["job_id"]] = {
            "job_id": job["job_id"],
            "data": job["data"],
            "status": "completed",
        }
        return job

    def process_next(self):
        return self._process_next()

    def process_all(self):
        while self._queue:
            self._process_next()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)