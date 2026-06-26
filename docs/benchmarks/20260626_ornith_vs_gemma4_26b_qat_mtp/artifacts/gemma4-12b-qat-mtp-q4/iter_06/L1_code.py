from collections import deque
from typing import Dict, Any, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, Optional[dict]] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """
        Add a job to the queue and return its unique job_id.
        """
        self.queue.append(job_id)
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """
        Get the result of a completed job by its job_id.
        """
        return self.results.get(job_id)