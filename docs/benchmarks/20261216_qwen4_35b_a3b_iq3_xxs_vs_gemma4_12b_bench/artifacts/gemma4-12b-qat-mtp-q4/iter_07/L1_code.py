from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Deque ensures FIFO order for the internal storage
        self.queue = deque()
        # Dictionary to store results of completed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append({"id": job_id, "data": data})
        return job_id

    def process_next_job(self) -> None:
        """
        Helper method to process the next job in the queue.
        This is necessary to satisfy the FIFO processing requirement 
        and populate the results dictionary.
        """
        if self.queue:
            job = self.queue.popleft()
            job_id = job["id"]
            data = job["data"]
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)