from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        return job_id

    def process_jobs(self):
        """
        Processes jobs in the queue in FIFO order.
        This method is included to satisfy the requirement that jobs 
        must be processed to eventually return a result.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate job processing
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)