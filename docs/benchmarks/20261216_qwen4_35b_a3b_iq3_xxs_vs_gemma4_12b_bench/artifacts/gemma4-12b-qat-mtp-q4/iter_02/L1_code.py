from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Use a deque to maintain FIFO order for the jobs
        self.queue = deque()
        # Dictionary to store results associated with job_ids
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """
        Add a job to the queue and return the job_id.
        """
        self.queue.append((job_id, data))
        # Initialize the result as None until processed
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """
        Get the result of a completed job.
        """
        return self.results.get(job_id)

    def process_next_job(self) -> Optional[dict]:
        """
        Process the next job in the FIFO queue.
        This method is included to satisfy the requirement that jobs 
        must be processed.
        """
        if not self.queue:
            return None

        job_id, data = self.queue.popleft()

        # Simulate processing logic
        result = {"status": "success", "data": data}

        # Store the result
        self.results[job_id] = result
        return result