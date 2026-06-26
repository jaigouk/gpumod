from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # The queue stores the jobs in FIFO order
        self.queue: deque = deque()
        # The results dictionary stores the outcome of processed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """
        Add a job to the queue and return its unique job_id.
        """
        self.queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """
        Get the result of a completed job by its job_id.
        Returns None if the job hasn't been completed.
        """
        return self.results.get(job_id)

    def process_jobs(self):
        """
        Internal helper to process jobs in FIFO order. 
        This satisfies the requirement that jobs should be processed in FIFO order.
        """
        while self.queue:
            job = self.queue.popleft()
            job_id = job["job_id"]
            data = job["data"]

            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}