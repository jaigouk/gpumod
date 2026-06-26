from collections import deque
import uuid
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_jobs(self):
        while self._queue:
            job = self._queue.popleft()
            result = self._process(job["data"])
            self._results[job["job_id"]] = result

    def _process(self, data: dict) -> dict:
        task = data.get("task", "unknown")
        return {"status": "completed", "task": task, "result": f"Processed: {task}"}