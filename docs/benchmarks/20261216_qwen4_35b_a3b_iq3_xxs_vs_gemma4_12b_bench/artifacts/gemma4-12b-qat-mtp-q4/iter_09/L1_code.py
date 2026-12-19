from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Using a deque to maintain FIFO order for the jobs
        self.queue: deque[tuple[str, dict]] = deque()
        # Dictionary to store results of completed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)

    def complete_job(self, job_id: str, result: dict):
        """
        Helper method to mark a job as completed.
        This allows the get_result method to retrieve the data.
        """
        self.results[job_id] = result