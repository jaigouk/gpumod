from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append((job_id, data))
        return job_id

    def process_next_job(self) -> None:
        """
        Processes the next job in the FIFO queue.
        This method is necessary to fulfill the processing requirement.
        """
        if self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)