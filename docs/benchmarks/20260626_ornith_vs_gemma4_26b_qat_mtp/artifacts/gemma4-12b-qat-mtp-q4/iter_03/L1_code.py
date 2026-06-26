from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Stores jobs in FIFO order
        self.queue: deque = deque()
        # Stores the results of completed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append({"job_id": job_id, "data": data})
        return job_id

    def complete_job(self, job_id: str, result: dict) -> None:
        """
        Helper method to mark a job as processed and store its result.
        This allows the get_result method to retrieve the finished data.
        """
        self.results[job_id] = result

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job, return None if not processed."""
        return self.results.get(job_id)