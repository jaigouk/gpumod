from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append(job_id)
        self.jobs[job_id] = {"data": data, "result": None}
        return job_id

    def process_next(self):
        """Processes the next job in the FIFO queue."""
        if not self.queue:
            return None

        job_id = self.queue.popleft()
        job = self.jobs.get(job_id)

        if job:
            # Simulate processing logic
            job["result"] = {"status": "completed", "processed_data": job["data"]}
            return job_id
        return None

    def get_result(self, job_id: str) -> Optional[dict]:
        job = self.jobs.get(job_id)
        if job:
            return job["result"]
        return None