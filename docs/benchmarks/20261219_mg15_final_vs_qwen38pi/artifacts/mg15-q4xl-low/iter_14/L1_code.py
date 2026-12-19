from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self.queue: deque = deque()
        self.jobs: dict[str, dict] = {}
        self.results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id not in self.jobs:
            self.jobs[job_id] = data
            self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_next(self) -> dict | None:
        if not self.queue:
            return None
        job_id, data = self.queue.popleft()
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        self.results[job_id] = result
        return result

    def process_all(self) -> list[dict]:
        processed = []
        while self.queue:
            result = self.process_next()
            if result is not None:
                processed.append(result)
        return processed