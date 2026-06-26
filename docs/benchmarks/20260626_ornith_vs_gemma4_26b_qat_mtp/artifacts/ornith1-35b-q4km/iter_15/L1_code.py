from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[str] = deque()
        self._jobs: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")
        self._jobs[job_id] = {"data": data, "result": None, "status": "pending"}
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        job = self._jobs.get(job_id)
        if not job or job["status"] != "completed":
            return None
        return job["result"]

    def process_next(self) -> Optional[str]:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["result"] = {"status": "completed", "data": job["data"]}
        job["status"] = "completed"
        return job_id

    def process_all(self) -> list[str]:
        processed = []
        while self._queue:
            job_id = self.process_next()
            if job_id:
                processed.append(job_id)
        return processed