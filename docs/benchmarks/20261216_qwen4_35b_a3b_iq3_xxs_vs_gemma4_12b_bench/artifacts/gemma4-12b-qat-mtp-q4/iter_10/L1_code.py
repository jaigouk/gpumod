from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue: deque = deque()
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        self.queue.append((job_id, data))
        return job_id

    def process_jobs(self):
        """Process all jobs currently in the queue in FIFO order."""
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic here
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)