from collections import deque
import uuid


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            job_id = f"{job_id}-{uuid.uuid4().hex[:8]}"
        self._queue.append(job_id)
        self._jobs[job_id] = {
            "data": data,
            "result": None,
            "status": "pending",
        }
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["result"] = {
            "job_id": job_id,
            "status": "completed",
            "data": job["data"],
        }
        job["status"] = "completed"
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return job["result"]