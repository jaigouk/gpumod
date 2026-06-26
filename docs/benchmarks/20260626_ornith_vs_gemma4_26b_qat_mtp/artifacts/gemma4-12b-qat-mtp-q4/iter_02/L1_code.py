from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append({"job_id": job_id, "data": data})
        return job_id

    def process_jobs(self):
        """Process jobs in FIFO order and store results."""
        while self.queue:
            job = self.queue.popleft()
            job_id = job["job_id"]
            data = job["data"]

            # Simulate processing logic
            self.results[job_id] = {
                "status": "completed",
                "data": data,
                "result": f"Processed {data.get('task', 'no_task')}"
            }

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)