from collections import deque
from typing import Callable, Any


class JobQueue:
    def __init__(self, processor: Callable[[str, dict], dict] | None = None):
        self._jobs = deque()
        self._results = {}
        self._processor = processor

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or any(job["job_id"] == job_id for job in self._jobs):
            raise ValueError(f"Job ID '{job_id}' is already in the queue or processed")
        self._jobs.append({"job_id": job_id, "data": data})
        return job_id

    def process_next(self) -> dict | None:
        if not self._jobs:
            return None
        job = self._jobs.popleft()
        if self._processor is not None:
            result = self._processor(job["job_id"], job["data"])
        else:
            result = {
                "job_id": job["job_id"],
                "status": "completed",
                "data": job["data"],
            }
        self._results[job["job_id"]] = result
        return result

    def process_all(self) -> list[dict]:
        results = []
        while self._jobs:
            results.append(self.process_next())
        return results

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def pending_count(self) -> int:
        return len(self._jobs)