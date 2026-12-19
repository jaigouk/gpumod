from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_next_job(self):
        """
        Helper method to process the next job in the queue in FIFO order.
        While not explicitly requested in the method list, it is required 
        to fulfill the 'processed' and 'FIFO' requirements.
        """
        if self.queue:
            job_id, data = self.queue.popleft()
            # Placeholder for actual processing logic
            self.results[job_id] = {"status": "completed", "data": data}