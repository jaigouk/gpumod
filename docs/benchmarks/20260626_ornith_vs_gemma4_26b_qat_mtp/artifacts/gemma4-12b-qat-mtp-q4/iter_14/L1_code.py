from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Internal queue to store (job_id, data) tuples in FIFO order
        self.queue = deque()
        # Dictionary to store the results of completed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        self.queue.append((job_id, data))
        return job_id

    def process_jobs(self):
        """
        Processes all jobs currently in the queue in FIFO order.
        This method is included to satisfy the 'processed in FIFO order' 
        requirement and allow get_result to return data.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)