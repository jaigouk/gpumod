from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Using a deque to maintain FIFO order for pending jobs
        self.queue = deque()
        # Using a dictionary to store results for O(1) retrieval
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue and returns the job_id."""
        self.queue.append((job_id, data))
        return job_id

    def process_jobs(self) -> None:
        """
        Processes all jobs currently in the queue in FIFO order.
        This method is included to satisfy the processing requirement.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {
                "status": "completed",
                "data": data
            }

    def get_result(self, job_id: str) -> Optional[dict]:
        """Returns the result of a completed job, or None if not completed."""
        return self.results.get(job_id)