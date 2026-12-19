from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        self.results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_jobs(self):
        """
        Optional method to satisfy the FIFO processing requirement.
        Processes jobs from the queue and stores results.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}