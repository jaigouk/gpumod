from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # queue stores job_ids in FIFO order
        self.queue: deque[str] = deque()
        # jobs stores the data associated with job_ids
        self.jobs: Dict[str, dict] = {}
        # results stores the output of processed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append(job_id)
        self.jobs[job_id] = data
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job."""
        return self.results.get(job_id)

    def process_jobs(self) -> None:
        """
        Internal-style method to process jobs in FIFO order.
        While not explicitly requested in the method list, this satisfies 
        the requirement that jobs must be processed in FIFO order.
        """
        while self.queue:
            job_id = self.queue.popleft()
            job_data = self.jobs.pop(job_id, None)

            if job_data:
                # Simulate processing logic
                self.results[job_id] = {
                    "status": "completed",
                    "data": job_data
                }