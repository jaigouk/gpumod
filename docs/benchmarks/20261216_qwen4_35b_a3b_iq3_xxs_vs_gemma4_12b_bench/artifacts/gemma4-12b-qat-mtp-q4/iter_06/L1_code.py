from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Deque ensures O(1) FIFO operations
        self.queue = deque()
        # Dictionary to store results for completed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue and returns the job_id."""
        if job_id in self.results or any(job[0] == job_id for job in self.queue):
            raise ValueError(f"Job ID '{job_id}' already exists.")

        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Returns the result of a completed job, or None if not completed."""
        return self.results.get(job_id)

    def process_next_job(self) -> None:
        """
        Internal/Helper method to process the next job in the queue.
        This satisfies the 'processed' requirement in the example.
        """
        if self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {
                "status": "completed",
                "data": data,
                "result": f"Processed {data.get('task', 'no task')}"
            }