from collections import deque
from copy import deepcopy


class JobQueue:
    def __init__(self):
        self._pending = deque()
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise ValueError("data must be a dict")
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")

        self._jobs[job_id] = {
            "data": deepcopy(data),
            "status": "pending",
            "result": None,
        }
        self._pending.append(job_id)
        return job_id

    def process_next_job(self) -> dict | None:
        if not self._pending:
            return None

        job_id = self._pending.popleft()
        job = self._jobs[job_id]
        result = {
            "job_id": job_id,
            "data": deepcopy(job["data"]),
            "status": "completed",
        }
        job["status"] = "completed"
        job["result"] = result
        return deepcopy(result)

    def process_all_jobs(self) -> list:
        results = []
        while self._pending:
            results.append(self.process_next_job())
        return results

    def get_result(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None or job["status"] != "completed":
            return None
        return deepcopy(job["result"])