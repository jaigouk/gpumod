from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)

    def process_jobs(self):
        """
        Processes all jobs in the queue in FIFO order.
        This method is included to fulfill the 'until they are processed' 
        requirement, allowing results to be stored.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate job processing logic
            self.results[job_id] = {"status": "completed", "data": data}