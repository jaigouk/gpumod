from collections import deque
from typing import Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self.results.get(job_id)

    def process_next_job(self) -> Optional[str]:
        if not self.queue:
            return None

        job_id, data = self.queue.popleft()
        # Simulate processing the job
        result = {"status": "completed", "processed_data": data}
        self.results[job_id] = result
        return job_id