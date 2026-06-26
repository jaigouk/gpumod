from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue: deque[tuple[str, dict]] = deque()
        self.results: Dict[str, dict | None] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self.results:
            raise ValueError(f"Job ID '{job_id}' already exists.")

        self.queue.append((job_id, data))
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_next(self) -> None:
        """
        Internal helper to simulate the processing of the next job in FIFO order.
        This fulfills the requirement of jobs being processed and stored 
        until completion.
        """
        if self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}