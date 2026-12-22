from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self.queue: deque = deque()
        self.jobs: Dict[str, dict] = {}
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self.jobs or job_id in self.results:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self.jobs[job_id] = data
        self.queue.append((job_id, data))
        self._process_queue()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def _process_queue(self) -> None:
        while self.queue:
            job_id, data = self.queue.popleft()
            self.results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }
            self.jobs.pop(job_id, None)