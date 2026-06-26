from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._jobs: deque = deque()
        self._results: dict = {}
        self._processed: set = set()

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs.append({"job_id": job_id, "data": data, "status": "pending"})
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        if job_id in self._processed and job_id in self._results:
            return self._results[job_id]
        return None

    def process(self):
        while self._jobs:
            job = self._jobs.popleft()
            if job["status"] == "pending":
                result = self._execute_job(job["data"])
                self._results[job["job_id"]] = result
                self._processed.add(job["job_id"])
                job["status"] = "completed"
            else:
                break

    def _execute_job(self, data: dict) -> dict:
        return {"status": "completed", "data": data}