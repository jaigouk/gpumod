from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self.results.get(job_id)

    def process_jobs(self):
        """Processes all jobs currently in the queue in FIFO order."""
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            result = {"status": "completed", "processed_data": data}
            self.results[job_id] = result