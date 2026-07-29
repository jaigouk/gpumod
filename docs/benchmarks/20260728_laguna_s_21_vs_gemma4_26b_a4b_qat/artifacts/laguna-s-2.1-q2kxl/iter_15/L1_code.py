from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        if job_id in self.results:
            return self.results[job_id]
        # Process jobs in FIFO order to reach the requested one
        while self.queue:
            current_job_id, data = self.queue.popleft()
            # Simulate processing
            result = {"status": "completed", "data": data}
            self.results[current_job_id] = result
            if current_job_id == job_id:
                return result
        return None

# Example usage:
queue = JobQueue()
job_id = queue.add_job("job1", {"task": "process_data"})
result = queue.get_result("job1")  # Triggers processing, returns result