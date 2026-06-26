from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # deque provides O(1) popleft() for FIFO order
        self.queue = deque()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        if job_id in self.jobs:
            raise ValueError(f"Job ID '{job_id}' already exists.")

        self.jobs[job_id] = data
        self.queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)

    def process_next_job(self) -> Optional[dict]:
        """
        Processes the next job in the queue (FIFO).
        This method is added to satisfy the 'processed in FIFO order' requirement.
        """
        if not self.queue:
            return None

        job_id = self.queue.popleft()
        data = self.jobs[job_id]

        # Simulate processing logic
        result = {
            "job_id": job_id,
            "status": "completed",
            "output": f"Processed: {data.get('task', 'no task')}"
        }

        self.results[job_id] = result
        return result