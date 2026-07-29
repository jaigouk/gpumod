from collections import deque
import heapq

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}
        self.counter = 0

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((data, job_id))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_jobs(self):
        while self.queue:
            data, job_id = self.queue.popleft()
            # Simulate processing the job
            result = {"status": "completed", "data_received": data}
            self.results[job_id] = result